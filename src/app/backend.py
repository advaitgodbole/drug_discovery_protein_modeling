"""Data access layer for the Drug Discovery app.

Connects to Databricks SQL warehouse to read protein, compound,
interaction, and LLM analysis tables. Also provides an LLM chat
interface via the Foundation Model API.
"""

import os
import json
from databricks.sdk.core import Config
from databricks import sql


CATALOG = os.getenv("DATABRICKS_CATALOG", "advaitgodbole")
SCHEMA = os.getenv("DATABRICKS_SCHEMA", "drug_discovery")
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"


def _strip_scheme(host):
    """Remove https:// or http:// prefix from hostname."""
    if host and host.startswith("https://"):
        return host[len("https://"):]
    if host and host.startswith("http://"):
        return host[len("http://"):]
    return host


def _esc(value):
    """Escape single quotes for safe SQL string interpolation."""
    if value is None:
        return ""
    return str(value).replace("'", "''")


class DrugDiscoveryBackend:
    def __init__(self):
        self.cfg = Config()
        self._conn = None
        self._hostname = _strip_scheme(self.cfg.host)

    @property
    def conn(self):
        if self._conn is None:
            self._conn = sql.connect(
                server_hostname=self._hostname,
                http_path=f"/sql/1.0/warehouses/{WAREHOUSE_ID}",
                credentials_provider=lambda: self.cfg.authenticate,
            )
        return self._conn

    def _query(self, query_text):
        with self.conn.cursor() as cursor:
            cursor.execute(query_text)
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            return [dict(zip(columns, row)) for row in rows]

    # ---- Protein Explorer ----

    def get_proteins(self, limit=100):
        return self._query(f"""
            SELECT protein_id, name, gene_name, organism, sequence_length,
                   molecular_weight_kda, structure_class, function_category,
                   disease_association
            FROM {CATALOG}.{SCHEMA}.proteins
            ORDER BY protein_id
            LIMIT {limit}
        """)

    def get_protein_detail(self, protein_id):
        rows = self._query(f"""
            SELECT p.*, f.hydrophobicity_index, f.isoelectric_point,
                   f.sequence_complexity, f.net_charge_ph7, f.aromaticity,
                   f.aa_composition
            FROM {CATALOG}.{SCHEMA}.proteins p
            LEFT JOIN {CATALOG}.{SCHEMA}.protein_features f
                ON p.protein_id = f.protein_id
            WHERE p.protein_id = '{_esc(protein_id)}'
        """)
        return rows[0] if rows else None

    def get_protein_llm_analysis(self, protein_id):
        rows = self._query(f"""
            SELECT druggability_score, druggability_rationale,
                   suggested_compound_classes, binding_site_characteristics,
                   recommended_assay_types, risk_factors, priority_level
            FROM {CATALOG}.{SCHEMA}.llm_protein_analysis
            WHERE protein_id = '{_esc(protein_id)}'
        """)
        return rows[0] if rows else None

    def search_proteins(self, search_term, disease_filter=None, function_filter=None):
        conditions = []
        if search_term:
            safe_term = _esc(search_term.lower())
            conditions.append(
                f"(LOWER(name) LIKE '%{safe_term}%' "
                f"OR LOWER(gene_name) LIKE '%{safe_term}%')"
            )
        if disease_filter and disease_filter != "All":
            conditions.append(f"disease_association = '{_esc(disease_filter)}'")
        if function_filter and function_filter != "All":
            conditions.append(f"function_category = '{_esc(function_filter)}'")

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        return self._query(f"""
            SELECT protein_id, name, gene_name, sequence_length,
                   function_category, disease_association
            FROM {CATALOG}.{SCHEMA}.proteins
            {where}
            ORDER BY protein_id
            LIMIT 100
        """)

    # ---- Interactions ----

    def get_interactions_for_protein(self, protein_id):
        return self._query(f"""
            SELECT i.interaction_id, c.name AS compound_name,
                   c.compound_id, c.therapeutic_area, c.development_phase,
                   i.binding_affinity_nm, i.interaction_type,
                   i.selectivity_score, i.experimental_method
            FROM {CATALOG}.{SCHEMA}.interactions i
            JOIN {CATALOG}.{SCHEMA}.compounds c ON i.compound_id = c.compound_id
            WHERE i.protein_id = '{_esc(protein_id)}'
            ORDER BY i.binding_affinity_nm ASC
            LIMIT 50
        """)

    def get_top_interactions(self, therapeutic_area=None, max_affinity=None, limit=50):
        conditions = []
        if therapeutic_area and therapeutic_area != "All":
            conditions.append(f"c.therapeutic_area = '{_esc(therapeutic_area)}'")
        if max_affinity:
            conditions.append(f"i.binding_affinity_nm <= {max_affinity}")

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        return self._query(f"""
            SELECT i.interaction_id, p.name AS protein_name, p.gene_name,
                   p.disease_association, c.name AS compound_name,
                   c.therapeutic_area, c.development_phase,
                   i.binding_affinity_nm, i.interaction_type,
                   i.selectivity_score
            FROM {CATALOG}.{SCHEMA}.interactions i
            JOIN {CATALOG}.{SCHEMA}.proteins p ON i.protein_id = p.protein_id
            JOIN {CATALOG}.{SCHEMA}.compounds c ON i.compound_id = c.compound_id
            {where}
            ORDER BY i.binding_affinity_nm ASC
            LIMIT {limit}
        """)

    def get_interaction_stats(self):
        return self._query(f"""
            SELECT
                p.disease_association,
                COUNT(*) AS num_interactions,
                ROUND(AVG(i.binding_affinity_nm), 2) AS avg_binding_affinity_nm,
                ROUND(AVG(i.selectivity_score), 4) AS avg_selectivity,
                COUNT(DISTINCT i.protein_id) AS num_proteins,
                COUNT(DISTINCT i.compound_id) AS num_compounds
            FROM {CATALOG}.{SCHEMA}.interactions i
            JOIN {CATALOG}.{SCHEMA}.proteins p ON i.protein_id = p.protein_id
            GROUP BY p.disease_association
            ORDER BY num_interactions DESC
        """)

    # ---- LLM Chat ----

    def chat_about_protein(self, protein_id, user_message, history):
        """Send a message to the LLM enriched with protein context."""
        import requests

        protein = self.get_protein_detail(protein_id) if protein_id else None
        analysis = self.get_protein_llm_analysis(protein_id) if protein_id else None
        interactions = self.get_interactions_for_protein(protein_id) if protein_id else []

        context_parts = []
        if protein:
            context_parts.append(
                f"Protein: {protein['name']} (Gene: {protein['gene_name']})\n"
                f"Organism: {protein['organism']}\n"
                f"Function: {protein['function_category']}\n"
                f"Disease: {protein['disease_association']}\n"
                f"Structure: {protein['structure_class']}\n"
                f"Sequence Length: {protein['sequence_length']} residues\n"
                f"MW: {protein['molecular_weight_kda']} kDa"
            )
            if protein.get("hydrophobicity_index") is not None:
                context_parts.append(
                    f"Hydrophobicity: {protein['hydrophobicity_index']}\n"
                    f"Isoelectric Point: {protein['isoelectric_point']}\n"
                    f"Net Charge (pH 7.4): {protein['net_charge_ph7']}\n"
                    f"Aromaticity: {protein['aromaticity']}"
                )

        if analysis:
            context_parts.append(
                f"\nDruggability Score: {analysis['druggability_score']}\n"
                f"Priority: {analysis['priority_level']}\n"
                f"Rationale: {analysis['druggability_rationale']}\n"
                f"Suggested Compounds: {analysis['suggested_compound_classes']}\n"
                f"Binding Site: {analysis['binding_site_characteristics']}"
            )

        if interactions:
            top_5 = interactions[:5]
            interaction_text = "\n".join(
                f"  - {r['compound_name']}: {r['binding_affinity_nm']} nM "
                f"({r['interaction_type']}, {r['development_phase']})"
                for r in top_5
            )
            context_parts.append(f"\nTop interactions:\n{interaction_text}")

        context = "\n".join(context_parts)
        system_prompt = (
            "You are an expert drug discovery scientist and computational biologist. "
            "You help researchers analyze protein targets, suggest drug candidates, "
            "and interpret experimental data. Be scientifically rigorous but accessible.\n\n"
        )
        if context:
            system_prompt += f"Current protein context:\n{context}"

        messages = [{"role": "system", "content": system_prompt}]
        for msg_pair in history:
            if msg_pair[0]:
                messages.append({"role": "user", "content": msg_pair[0]})
            if msg_pair[1]:
                messages.append({"role": "assistant", "content": msg_pair[1]})
        messages.append({"role": "user", "content": user_message})

        headers = {
            **self.cfg.authenticate(),
            "Content-Type": "application/json",
        }
        payload = {
            "model": LLM_ENDPOINT,
            "messages": messages,
            "max_tokens": 1024,
            "temperature": 0.4,
        }
        resp = requests.post(
            f"https://{self._hostname}/serving-endpoints/{LLM_ENDPOINT}/invocations",
            headers=headers,
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    # ---- Dropdown helpers ----

    def get_disease_options(self):
        rows = self._query(f"""
            SELECT DISTINCT disease_association
            FROM {CATALOG}.{SCHEMA}.proteins
            ORDER BY disease_association
        """)
        return ["All"] + [r["disease_association"] for r in rows]

    def get_function_options(self):
        rows = self._query(f"""
            SELECT DISTINCT function_category
            FROM {CATALOG}.{SCHEMA}.proteins
            ORDER BY function_category
        """)
        return ["All"] + [r["function_category"] for r in rows]

    def get_therapeutic_area_options(self):
        rows = self._query(f"""
            SELECT DISTINCT therapeutic_area
            FROM {CATALOG}.{SCHEMA}.compounds
            ORDER BY therapeutic_area
        """)
        return ["All"] + [r["therapeutic_area"] for r in rows]

    def get_protein_choices(self):
        rows = self._query(f"""
            SELECT protein_id, name, gene_name
            FROM {CATALOG}.{SCHEMA}.proteins
            ORDER BY name
            LIMIT 500
        """)
        return {f"{r['name']} ({r['gene_name']})": r["protein_id"] for r in rows}
