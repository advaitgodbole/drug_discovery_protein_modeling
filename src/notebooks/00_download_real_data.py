# Databricks notebook source
# MAGIC %md
# MAGIC # Drug Discovery - Real Data Download (UniProt + ChEMBL)
# MAGIC Downloads real-world protein and compound data from public APIs and writes to the
# MAGIC same 4 Delta tables used by the synthetic pipeline:
# MAGIC - `proteins` (~500 rows) from UniProt
# MAGIC - `compounds` (~1000 rows) from ChEMBL
# MAGIC - `interactions` (~3000 rows) from ChEMBL activities
# MAGIC - `experiment_results` (~5000 rows) from ChEMBL activities

# COMMAND ----------

# MAGIC %pip install requests chembl_webresource_client
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import time
import requests
from datetime import date
from collections import defaultdict

from chembl_webresource_client.new_client import new_client
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType,
    BooleanType, DateType,
)

dbutils.widgets.text("catalog", "advaitgodbole")
dbutils.widgets.text("schema", "drug_discovery")
dbutils.widgets.dropdown("overwrite", "false", ["true", "false"])

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
OVERWRITE = dbutils.widgets.get("overwrite").lower() == "true"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Early-exit check

# COMMAND ----------

TABLES = ["proteins", "compounds", "interactions", "experiment_results"]

if not OVERWRITE:
    all_exist = True
    for t in TABLES:
        try:
            spark.table(f"{CATALOG}.{SCHEMA}.{t}").limit(1).collect()
        except Exception:
            all_exist = False
            break

    if all_exist:
        print("All 4 tables already exist and overwrite=false. Skipping download.")
        for t in TABLES:
            cnt = spark.table(f"{CATALOG}.{SCHEMA}.{t}").count()
            print(f"  {CATALOG}.{SCHEMA}.{t}: {cnt} rows")
        dbutils.notebook.exit("Tables already exist — skipped download.")

print("Proceeding with real data download …")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 — Download proteins from UniProt

# COMMAND ----------

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

KEYWORD_QUERIES = [
    "keyword:KW-0418",   # Kinase
    "keyword:KW-0675",   # Receptor
    "keyword:KW-0645",   # Protease
    "keyword:KW-0813",   # Transport
    "keyword:KW-0805",   # Transferase
    "keyword:KW-0378",   # Hydrolase
]

FUNCTION_KEYWORD_MAP = {
    "Kinase": "Enzyme",
    "Transferase": "Enzyme",
    "Hydrolase": "Enzyme",
    "Protease": "Enzyme",
    "Receptor": "Receptor",
    "Transport": "Transporter",
    "Ion channel": "Transporter",
}

DISEASE_CATEGORIES = {
    "cancer": "Cancer",
    "tumor": "Cancer",
    "oncog": "Cancer",
    "leukemia": "Cancer",
    "lymphoma": "Cancer",
    "carcinoma": "Cancer",
    "melanoma": "Cancer",
    "alzheimer": "Alzheimer's",
    "parkinson": "Alzheimer's",
    "neurodegenerat": "Alzheimer's",
    "dementia": "Alzheimer's",
    "diabetes": "Diabetes",
    "insulin": "Diabetes",
    "metabolic": "Diabetes",
    "obesity": "Diabetes",
    "cardiac": "Cardiovascular",
    "cardio": "Cardiovascular",
    "heart": "Cardiovascular",
    "hypertens": "Cardiovascular",
    "athero": "Cardiovascular",
    "hiv": "Infectious",
    "viral": "Infectious",
    "malaria": "Infectious",
    "hepatitis": "Infectious",
    "influenza": "Infectious",
    "tubercul": "Infectious",
    "sars": "Infectious",
    "autoimmun": "Autoimmune",
    "arthritis": "Autoimmune",
    "lupus": "Autoimmune",
    "sclerosis": "Autoimmune",
    "inflammat": "Autoimmune",
    "psoriasis": "Autoimmune",
}

STRUCTURE_KEYWORD_MAP = {
    "Helix": "Alpha-helix",
    "Beta strand": "Beta-sheet",
    "Turn": "Alpha-Beta",
}


def _classify_disease(text: str) -> str:
    if not text:
        return "Cancer"
    low = text.lower()
    for fragment, category in DISEASE_CATEGORIES.items():
        if fragment in low:
            return category
    return "Cancer"


def _classify_function(keywords: list[str]) -> str:
    for kw in keywords:
        for frag, cat in FUNCTION_KEYWORD_MAP.items():
            if frag.lower() in kw.lower():
                return cat
    return "Enzyme"


def _classify_structure(keywords: list[str]) -> str:
    for kw in keywords:
        for frag, cls in STRUCTURE_KEYWORD_MAP.items():
            if frag.lower() in kw.lower():
                return cls
    return "Alpha-Beta"


def _first_pdb(xrefs: list) -> str:
    for ref in xrefs or []:
        if ref.get("database") == "PDB":
            return ref["id"]
    return ""


def fetch_uniprot_proteins(target_count: int = 500) -> list[dict]:
    """Fetch reviewed human drug-target proteins from UniProt REST API."""
    collected = {}
    per_page = 250

    for kw_query in KEYWORD_QUERIES:
        if len(collected) >= target_count:
            break

        query = f"(reviewed:true) AND (organism_id:9606) AND {kw_query}"
        params = {
            "query": query,
            "format": "json",
            "size": per_page,
            "fields": "accession,protein_name,gene_names,organism_name,length,mass,sequence,cc_disease,xref_pdb,keyword",
        }

        cursor = None
        while len(collected) < target_count:
            if cursor:
                params["cursor"] = cursor

            for attempt in range(3):
                resp = requests.get(UNIPROT_SEARCH_URL, params=params, timeout=60)
                if resp.status_code == 200:
                    break
                time.sleep(2 ** attempt)
            else:
                print(f"  Warning: UniProt request failed for {kw_query}, skipping.")
                break

            data = resp.json()
            results = data.get("results", [])
            if not results:
                break

            for entry in results:
                acc = entry.get("primaryAccession", "")
                if acc in collected or len(collected) >= target_count:
                    continue

                keywords = [k.get("name", "") for k in entry.get("keywords", [])]
                disease_text = ""
                for comment in entry.get("comments", []):
                    if comment.get("commentType") == "DISEASE":
                        disease_text += " ".join(
                            t.get("value", "") for t in comment.get("texts", [])
                        )

                rec_name = entry.get("proteinDescription", {}).get("recommendedName", {})
                full_name = rec_name.get("fullName", {}).get("value", acc)

                genes = entry.get("genes", [])
                gene_name = genes[0].get("geneName", {}).get("value", "") if genes else ""

                organism = entry.get("organism", {}).get("scientificName", "Homo sapiens")

                seq_obj = entry.get("sequence", {})
                sequence = seq_obj.get("value", "")
                seq_length = seq_obj.get("length", len(sequence))
                mol_weight = seq_obj.get("molWeight", 0)

                xrefs = entry.get("uniProtKBCrossReferences", [])

                collected[acc] = {
                    "protein_id": acc,
                    "name": full_name[:200],
                    "gene_name": gene_name[:50] or acc,
                    "organism": organism,
                    "sequence": sequence,
                    "sequence_length": int(seq_length),
                    "molecular_weight_kda": round(float(mol_weight) / 1000.0, 2),
                    "structure_class": _classify_structure(keywords),
                    "function_category": _classify_function(keywords),
                    "disease_association": _classify_disease(disease_text),
                    "pdb_id": _first_pdb(xrefs),
                }

            link_header = resp.headers.get("Link", "")
            if 'rel="next"' in link_header:
                cursor = link_header.split('cursor=')[1].split('&')[0].split('>')[0]
            else:
                break

    proteins = list(collected.values())[:target_count]
    print(f"  Downloaded {len(proteins)} proteins from UniProt")
    return proteins

proteins_list = fetch_uniprot_proteins(500)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write proteins table

# COMMAND ----------

proteins_schema = StructType([
    StructField("protein_id", StringType(), False),
    StructField("name", StringType(), False),
    StructField("gene_name", StringType(), False),
    StructField("organism", StringType(), False),
    StructField("sequence", StringType(), False),
    StructField("sequence_length", IntegerType(), False),
    StructField("molecular_weight_kda", DoubleType(), False),
    StructField("structure_class", StringType(), False),
    StructField("function_category", StringType(), False),
    StructField("disease_association", StringType(), False),
    StructField("pdb_id", StringType(), False),
])

proteins_df = spark.createDataFrame(proteins_list, schema=proteins_schema)
proteins_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.proteins")
print(f"Wrote {proteins_df.count()} proteins to {CATALOG}.{SCHEMA}.proteins")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 — Map UniProt accessions to ChEMBL targets

# COMMAND ----------

def map_accessions_to_chembl_targets(accessions: list[str]) -> dict:
    """Map UniProt accessions -> ChEMBL target IDs via the target_components API."""
    target_api = new_client.target
    acc_to_target = {}

    batch_size = 50
    for i in range(0, len(accessions), batch_size):
        batch = accessions[i : i + batch_size]
        try:
            results = target_api.filter(
                target_components__accession__in=",".join(batch)
            ).only(["target_chembl_id", "target_components", "target_type"])

            for t in results:
                tid = t.get("target_chembl_id")
                for comp in t.get("target_components", []):
                    acc = comp.get("accession")
                    if acc in batch and acc not in acc_to_target:
                        acc_to_target[acc] = tid
        except Exception as e:
            print(f"  Warning: ChEMBL target lookup failed for batch {i}: {e}")

        if i % 200 == 0 and i > 0:
            print(f"  … mapped {len(acc_to_target)} accessions so far ({i}/{len(accessions)})")

    print(f"  Mapped {len(acc_to_target)} / {len(accessions)} accessions to ChEMBL targets")
    return acc_to_target

accessions = [p["protein_id"] for p in proteins_list]
acc_to_target = map_accessions_to_chembl_targets(accessions)
target_to_acc = {v: k for k, v in acc_to_target.items()}
target_chembl_ids = list(set(acc_to_target.values()))
print(f"  Unique ChEMBL targets: {len(target_chembl_ids)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 — Download compounds from ChEMBL

# COMMAND ----------

PHASE_MAP = {
    0: "Preclinical", 0.5: "Preclinical",
    1: "Phase I", 2: "Phase II",
    3: "Phase III", 4: "Approved",
}


def fetch_chembl_compounds(target_ids: list[str], target_count: int = 1000) -> list[dict]:
    """Fetch drug-like compounds associated with the given ChEMBL targets."""
    activity_api = new_client.activity
    molecule_api = new_client.molecule

    chembl_mol_ids = set()
    batch_size = 10
    for i in range(0, len(target_ids), batch_size):
        if len(chembl_mol_ids) >= target_count * 2:
            break
        batch = target_ids[i : i + batch_size]
        try:
            acts = activity_api.filter(
                target_chembl_id__in=",".join(batch),
                standard_type__in="IC50,Ki,Kd,EC50",
            ).only(["molecule_chembl_id"])
            for a in acts:
                chembl_mol_ids.add(a["molecule_chembl_id"])
                if len(chembl_mol_ids) >= target_count * 2:
                    break
        except Exception as e:
            print(f"  Warning: activity lookup failed for batch {i}: {e}")

    print(f"  Found {len(chembl_mol_ids)} candidate molecule IDs")

    compounds = []
    mol_ids_list = list(chembl_mol_ids)
    for i in range(0, len(mol_ids_list), batch_size * 5):
        if len(compounds) >= target_count:
            break
        batch = mol_ids_list[i : i + batch_size * 5]
        try:
            mols = molecule_api.filter(
                molecule_chembl_id__in=",".join(batch)
            ).only([
                "molecule_chembl_id", "pref_name", "molecule_structures",
                "molecule_properties", "max_phase", "indication_class",
            ])
            for mol in mols:
                if len(compounds) >= target_count:
                    break
                props = mol.get("molecule_properties") or {}
                structs = mol.get("molecule_structures") or {}
                smiles = structs.get("canonical_smiles", "")
                if not smiles:
                    continue

                mw = props.get("full_mwt")
                if mw is None:
                    continue
                mw = float(mw)
                if mw < 150.0 or mw > 1200.0:
                    continue

                logp_val = props.get("alogp")
                logp = float(logp_val) if logp_val is not None else 0.0

                hbd = props.get("hbd")
                hba = props.get("hba")

                max_phase = mol.get("max_phase")
                if max_phase is None:
                    max_phase = 0
                phase_label = PHASE_MAP.get(int(max_phase) if max_phase == int(max_phase) else max_phase, "Preclinical")

                chembl_id = mol["molecule_chembl_id"]
                name = mol.get("pref_name") or chembl_id
                indication = mol.get("indication_class") or ""

                compounds.append({
                    "compound_id": chembl_id,
                    "name": name[:200],
                    "smiles": smiles,
                    "molecular_weight": round(mw, 2),
                    "logp": round(logp, 2),
                    "num_h_donors": int(hbd) if hbd is not None else 0,
                    "num_h_acceptors": int(hba) if hba is not None else 0,
                    "target_class": indication[:100] if indication else "Small Molecule",
                    "development_phase": phase_label,
                    "therapeutic_area": indication[:100] if indication else "Oncology",
                })
        except Exception as e:
            print(f"  Warning: molecule fetch failed for batch {i}: {e}")

    compounds = compounds[:target_count]
    print(f"  Downloaded {len(compounds)} compounds from ChEMBL")
    return compounds

compounds_list = fetch_chembl_compounds(target_chembl_ids, 1000)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write compounds table

# COMMAND ----------

compounds_schema = StructType([
    StructField("compound_id", StringType(), False),
    StructField("name", StringType(), False),
    StructField("smiles", StringType(), False),
    StructField("molecular_weight", DoubleType(), False),
    StructField("logp", DoubleType(), False),
    StructField("num_h_donors", IntegerType(), False),
    StructField("num_h_acceptors", IntegerType(), False),
    StructField("target_class", StringType(), False),
    StructField("development_phase", StringType(), False),
    StructField("therapeutic_area", StringType(), False),
])

compounds_df = spark.createDataFrame(compounds_list, schema=compounds_schema)
compounds_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.compounds")
print(f"Wrote {compounds_df.count()} compounds to {CATALOG}.{SCHEMA}.compounds")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 — Download activities and build interactions + experiment_results

# COMMAND ----------

ASSAY_TYPE_MAP = {"B": "Binding", "F": "Functional", "A": "ADMET", "T": "Toxicity"}
INTERACTION_TYPE_MAP = {
    "IC50": "Inhibitor",
    "Ki": "Inhibitor",
    "Kd": "Inhibitor",
    "EC50": "Agonist",
}
PCHEMBL_TO_EFFICACY_SLOPE = 100.0 / 5.0  # map pchembl 5-10 -> 0-100%


def fetch_activities_and_build_tables(
    target_ids: list[str],
    compound_id_set: set[str],
    target_to_acc: dict[str, str],
    interaction_target: int = 3000,
    experiment_target: int = 5000,
):
    """Fetch ChEMBL activities, deduplicate into interactions and experiment_results."""
    activity_api = new_client.activity

    raw_activities = []
    batch_size = 10
    for i in range(0, len(target_ids), batch_size):
        if len(raw_activities) >= experiment_target * 2:
            break
        batch = target_ids[i : i + batch_size]
        try:
            acts = activity_api.filter(
                target_chembl_id__in=",".join(batch),
                standard_type__in="IC50,Ki,Kd,EC50",
                standard_units="nM",
            ).only([
                "activity_id", "molecule_chembl_id", "target_chembl_id",
                "standard_type", "standard_value", "standard_relation",
                "pchembl_value", "assay_type", "assay_cell_type",
                "assay_description", "document_year",
            ])
            for a in acts:
                mol_id = a.get("molecule_chembl_id", "")
                if mol_id not in compound_id_set:
                    continue
                val = a.get("standard_value")
                if val is None:
                    continue
                raw_activities.append(a)
                if len(raw_activities) >= experiment_target * 2:
                    break
        except Exception as e:
            print(f"  Warning: activity fetch failed for batch {i}: {e}")

        if i % 50 == 0 and i > 0:
            print(f"  … fetched {len(raw_activities)} raw activities ({i}/{len(target_ids)})")

    print(f"  Fetched {len(raw_activities)} raw activities from ChEMBL")

    # --- Deduplicate into interactions (best affinity per protein-compound pair) ---
    pair_best = {}
    for a in raw_activities:
        target_id = a.get("target_chembl_id", "")
        protein_id = target_to_acc.get(target_id, target_id)
        compound_id = a["molecule_chembl_id"]
        pair_key = (protein_id, compound_id)

        val = float(a["standard_value"])
        existing = pair_best.get(pair_key)
        if existing is None or val < existing["binding_affinity_nm"]:
            std_type = a.get("standard_type", "IC50")
            assay_type_code = a.get("assay_type", "B")
            pair_best[pair_key] = {
                "protein_id": protein_id,
                "compound_id": compound_id,
                "binding_affinity_nm": round(val, 3),
                "interaction_type": INTERACTION_TYPE_MAP.get(std_type, "Inhibitor"),
                "selectivity_score": 0.0,
                "experimental_method": ASSAY_TYPE_MAP.get(assay_type_code, "Binding"),
            }

    # Selectivity: ratio of best affinity to median affinity across all targets for each compound
    compound_affinities = defaultdict(list)
    for (_, cid), info in pair_best.items():
        compound_affinities[cid].append(info["binding_affinity_nm"])

    for key, info in pair_best.items():
        cid = key[1]
        affs = sorted(compound_affinities[cid])
        if len(affs) > 1:
            import statistics
            median_aff = statistics.median(affs)
            if median_aff > 0:
                info["selectivity_score"] = round(
                    min(1.0, info["binding_affinity_nm"] / median_aff), 4
                )
        else:
            info["selectivity_score"] = round(0.5, 4)

    interactions_list = []
    pair_to_interaction_id = {}
    for idx, (pair_key, info) in enumerate(list(pair_best.items())[:interaction_target]):
        iid = f"INT-{idx + 1:05d}"
        info["interaction_id"] = iid
        interactions_list.append(info)
        pair_to_interaction_id[pair_key] = iid

    print(f"  Built {len(interactions_list)} interactions")

    # --- Build experiment_results from individual activities ---
    experiments_list = []
    for a in raw_activities:
        if len(experiments_list) >= experiment_target:
            break

        target_id = a.get("target_chembl_id", "")
        protein_id = target_to_acc.get(target_id, target_id)
        compound_id = a["molecule_chembl_id"]
        pair_key = (protein_id, compound_id)
        iid = pair_to_interaction_id.get(pair_key)
        if iid is None:
            continue

        activity_id = a.get("activity_id", "")
        std_type = a.get("standard_type", "")
        val = float(a["standard_value"])
        doc_year = a.get("document_year")
        if doc_year:
            try:
                exp_date = date(int(doc_year), 1, 1)
            except (ValueError, TypeError):
                exp_date = date(2020, 1, 1)
        else:
            exp_date = date(2020, 1, 1)

        ic50 = val if std_type == "IC50" else 0.0
        ec50 = val if std_type == "EC50" else 0.0

        pchembl = a.get("pchembl_value")
        if pchembl is not None:
            try:
                efficacy = round(min(100.0, max(0.0, (float(pchembl) - 5.0) * PCHEMBL_TO_EFFICACY_SLOPE)), 1)
            except (ValueError, TypeError):
                efficacy = 50.0
        else:
            efficacy = 50.0

        assay_type_code = a.get("assay_type", "")
        toxicity = (assay_type_code == "T")
        desc = (a.get("assay_description") or "")[:200]
        cell_line = a.get("assay_cell_type") or ""

        experiments_list.append({
            "experiment_id": f"EXP-{len(experiments_list) + 1:06d}",
            "interaction_id": iid,
            "experiment_date": exp_date,
            "ic50_nm": round(ic50, 2),
            "ec50_nm": round(ec50, 2),
            "cell_line": cell_line,
            "efficacy_pct": efficacy,
            "toxicity_flag": toxicity,
            "notes": desc,
        })

    print(f"  Built {len(experiments_list)} experiment results")
    return interactions_list, experiments_list


compound_id_set = {c["compound_id"] for c in compounds_list}
interactions_list, experiments_list = fetch_activities_and_build_tables(
    target_chembl_ids, compound_id_set, target_to_acc, 3000, 5000,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write interactions table

# COMMAND ----------

interactions_schema = StructType([
    StructField("interaction_id", StringType(), False),
    StructField("protein_id", StringType(), False),
    StructField("compound_id", StringType(), False),
    StructField("binding_affinity_nm", DoubleType(), False),
    StructField("interaction_type", StringType(), False),
    StructField("selectivity_score", DoubleType(), False),
    StructField("experimental_method", StringType(), False),
])

interactions_df = spark.createDataFrame(interactions_list, schema=interactions_schema)
interactions_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.interactions")
print(f"Wrote {interactions_df.count()} interactions to {CATALOG}.{SCHEMA}.interactions")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write experiment_results table

# COMMAND ----------

experiments_schema = StructType([
    StructField("experiment_id", StringType(), False),
    StructField("interaction_id", StringType(), False),
    StructField("experiment_date", DateType(), False),
    StructField("ic50_nm", DoubleType(), False),
    StructField("ec50_nm", DoubleType(), False),
    StructField("cell_line", StringType(), False),
    StructField("efficacy_pct", DoubleType(), False),
    StructField("toxicity_flag", BooleanType(), False),
    StructField("notes", StringType(), False),
])

experiments_df = spark.createDataFrame(experiments_list, schema=experiments_schema)
experiments_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.experiment_results")
print(f"Wrote {experiments_df.count()} experiment results to {CATALOG}.{SCHEMA}.experiment_results")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

for table in TABLES:
    count = spark.table(f"{CATALOG}.{SCHEMA}.{table}").count()
    print(f"{CATALOG}.{SCHEMA}.{table}: {count} rows")
