"""Drug Discovery Protein Modeling - Gradio Application

A multi-tab interface for exploring proteins, chatting with an LLM
about drug discovery, and browsing drug-protein interactions.
"""

import os
import json
import gradio as gr
from backend import DrugDiscoveryBackend

backend = DrugDiscoveryBackend()

# Pre-load dropdown options at startup
PROTEIN_MAP = backend.get_protein_choices()
PROTEIN_NAMES = list(PROTEIN_MAP.keys())
DISEASE_OPTIONS = backend.get_disease_options()
FUNCTION_OPTIONS = backend.get_function_options()
THERAPEUTIC_OPTIONS = backend.get_therapeutic_area_options()


# --------------- Tab 1: Protein Explorer ---------------

def search_proteins(search_term, disease, function):
    rows = backend.search_proteins(search_term, disease, function)
    if not rows:
        return "No proteins found.", "", ""
    table_md = format_protein_table(rows)
    return table_md, "", ""


def format_protein_table(rows):
    header = "| Protein ID | Name | Gene | Length | Function | Disease |\n"
    header += "|---|---|---|---|---|---|\n"
    body = "\n".join(
        f"| {r['protein_id']} | {r['name']} | {r['gene_name']} | "
        f"{r['sequence_length']} | {r['function_category']} | {r['disease_association']} |"
        for r in rows
    )
    return header + body


def load_protein_detail(protein_name):
    if not protein_name or protein_name not in PROTEIN_MAP:
        return "Select a protein from the dropdown.", "", ""

    pid = PROTEIN_MAP[protein_name]
    detail = backend.get_protein_detail(pid)
    if not detail:
        return "Protein not found.", "", ""

    # Basic info card
    info_md = f"""## {detail['name']}
**Gene:** {detail['gene_name']} | **Organism:** {detail['organism']} | **PDB:** {detail['pdb_id']}

| Property | Value |
|---|---|
| Function | {detail['function_category']} |
| Disease Association | {detail['disease_association']} |
| Structure Class | {detail['structure_class']} |
| Sequence Length | {detail['sequence_length']} residues |
| Molecular Weight | {detail['molecular_weight_kda']} kDa |
"""

    # Biophysical features
    features_md = ""
    if detail.get("hydrophobicity_index") is not None:
        features_md = f"""### Biophysical Properties

| Property | Value | Interpretation |
|---|---|---|
| Hydrophobicity Index | {detail['hydrophobicity_index']:.4f} | {"Hydrophobic" if detail['hydrophobicity_index'] > 0 else "Hydrophilic"} |
| Isoelectric Point (pI) | {detail['isoelectric_point']:.2f} | {"Acidic" if detail['isoelectric_point'] < 7 else "Basic"} protein |
| Sequence Complexity | {detail['sequence_complexity']:.4f} | {"High" if detail['sequence_complexity'] > 0.8 else "Moderate" if detail['sequence_complexity'] > 0.6 else "Low"} complexity |
| Net Charge (pH 7.4) | {detail['net_charge_ph7']:.1f} | {"Positive" if detail['net_charge_ph7'] > 0 else "Negative" if detail['net_charge_ph7'] < 0 else "Neutral"} |
| Aromaticity | {detail['aromaticity']:.4f} | {detail['aromaticity']*100:.1f}% aromatic residues |
"""
        if detail.get("aa_composition"):
            try:
                comp = json.loads(detail["aa_composition"])
                top_5 = sorted(comp.items(), key=lambda x: x[1], reverse=True)[:5]
                comp_str = ", ".join(f"{aa}: {pct}%" for aa, pct in top_5)
                features_md += f"\n**Top amino acids:** {comp_str}\n"
            except (json.JSONDecodeError, TypeError):
                pass

    # LLM analysis
    analysis = backend.get_protein_llm_analysis(pid)
    analysis_md = ""
    if analysis:
        compounds = analysis.get("suggested_compound_classes", "[]")
        try:
            compounds = ", ".join(json.loads(compounds))
        except (json.JSONDecodeError, TypeError):
            pass

        risks = analysis.get("risk_factors", "[]")
        try:
            risks_list = json.loads(risks)
            risks = "\n".join(f"- {r}" for r in risks_list)
        except (json.JSONDecodeError, TypeError):
            pass

        assays = analysis.get("recommended_assay_types", "[]")
        try:
            assays = ", ".join(json.loads(assays))
        except (json.JSONDecodeError, TypeError):
            pass

        score = analysis.get("druggability_score", 0)
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))

        analysis_md = f"""### LLM Druggability Assessment

**Score:** {score:.2f} `{bar}` | **Priority:** {analysis.get('priority_level', 'N/A')}

**Rationale:** {analysis.get('druggability_rationale', 'N/A')}

**Suggested Compound Classes:** {compounds}

**Binding Site:** {analysis.get('binding_site_characteristics', 'N/A')}

**Recommended Assays:** {assays}

**Risk Factors:**
{risks}
"""

    full_features = features_md + "\n" + analysis_md if analysis_md else features_md
    seq_display = detail.get("sequence", "")
    wrapped_seq = "\n".join(seq_display[i:i+60] for i in range(0, len(seq_display), 60))

    return info_md, full_features, f"```\n>{detail['name']}\n{wrapped_seq}\n```"


# --------------- Tab 2: Drug Discovery Chat ---------------

def chat_fn(message, history, protein_name):
    pid = PROTEIN_MAP.get(protein_name) if protein_name else None
    response = backend.chat_about_protein(pid, message, history)
    return response


# --------------- Tab 3: Interaction Dashboard ---------------

def load_interaction_stats():
    stats = backend.get_interaction_stats()
    if not stats:
        return "No data available."

    header = "| Disease Area | Interactions | Avg Affinity (nM) | Avg Selectivity | Proteins | Compounds |\n"
    header += "|---|---|---|---|---|---|\n"
    body = "\n".join(
        f"| {r['disease_association']} | {r['num_interactions']} | "
        f"{r['avg_binding_affinity_nm']} | {r['avg_selectivity']} | "
        f"{r['num_proteins']} | {r['num_compounds']} |"
        for r in stats
    )
    return header + body


def load_top_interactions(therapeutic_area, max_affinity):
    max_val = float(max_affinity) if max_affinity else None
    rows = backend.get_top_interactions(therapeutic_area, max_val)
    if not rows:
        return "No interactions found."

    header = ("| Protein | Gene | Disease | Compound | Area | Phase | "
              "Affinity (nM) | Type | Selectivity |\n")
    header += "|---|---|---|---|---|---|---|---|---|\n"
    body = "\n".join(
        f"| {r['protein_name']} | {r['gene_name']} | {r['disease_association']} | "
        f"{r['compound_name']} | {r['therapeutic_area']} | {r['development_phase']} | "
        f"{r['binding_affinity_nm']:.2f} | {r['interaction_type']} | "
        f"{r['selectivity_score']:.4f} |"
        for r in rows
    )
    return header + body


def load_protein_interactions(protein_name):
    if not protein_name or protein_name not in PROTEIN_MAP:
        return "Select a protein to see its interactions."
    pid = PROTEIN_MAP[protein_name]
    rows = backend.get_interactions_for_protein(pid)
    if not rows:
        return "No interactions found for this protein."

    header = ("| Compound | Area | Phase | Affinity (nM) | Type | "
              "Selectivity | Method |\n")
    header += "|---|---|---|---|---|---|---|\n"
    body = "\n".join(
        f"| {r['compound_name']} | {r['therapeutic_area']} | "
        f"{r['development_phase']} | {r['binding_affinity_nm']:.2f} | "
        f"{r['interaction_type']} | {r['selectivity_score']:.4f} | "
        f"{r['experimental_method']} |"
        for r in rows
    )
    return header + body


# --------------- Build UI ---------------

with gr.Blocks(
    title="Drug Discovery - Protein Modeling",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="emerald"),
) as app:
    gr.Markdown(
        "# Drug Discovery & Protein Modeling\n"
        "Explore protein targets, analyze druggability with AI, and browse drug-protein interactions."
    )

    with gr.Tab("Protein Explorer"):
        with gr.Row():
            with gr.Column(scale=1):
                search_box = gr.Textbox(label="Search", placeholder="Search by name or gene...")
                disease_dd = gr.Dropdown(choices=DISEASE_OPTIONS, value="All", label="Disease Area")
                function_dd = gr.Dropdown(choices=FUNCTION_OPTIONS, value="All", label="Function")
                search_btn = gr.Button("Search", variant="primary")

            with gr.Column(scale=2):
                results_md = gr.Markdown(label="Search Results")

        gr.Markdown("---")

        protein_dd = gr.Dropdown(
            choices=PROTEIN_NAMES, label="Select Protein for Detail View",
            info="Choose a protein to see full details, features, and LLM analysis"
        )
        load_btn = gr.Button("Load Details", variant="primary")

        with gr.Row():
            with gr.Column():
                info_md = gr.Markdown(label="Protein Information")
            with gr.Column():
                features_md = gr.Markdown(label="Features & Analysis")

        sequence_md = gr.Markdown(label="Sequence")

        search_btn.click(
            search_proteins,
            inputs=[search_box, disease_dd, function_dd],
            outputs=[results_md, info_md, features_md],
        )
        load_btn.click(
            load_protein_detail,
            inputs=[protein_dd],
            outputs=[info_md, features_md, sequence_md],
        )

    with gr.Tab("Drug Discovery Chat"):
        gr.Markdown(
            "### AI-Powered Drug Discovery Assistant\n"
            "Select a protein target, then ask questions about druggability, "
            "binding sites, compound suggestions, or general drug discovery topics."
        )
        chat_protein_dd = gr.Dropdown(
            choices=PROTEIN_NAMES,
            label="Protein Context (optional)",
            info="The LLM will be given full context about this protein",
        )
        chat_interface = gr.ChatInterface(
            fn=chat_fn,
            additional_inputs=[chat_protein_dd],
            examples=[
                ["What drug classes might target this protein?"],
                ["Analyze the druggability of this target and suggest a screening strategy."],
                ["What are the key risk factors for developing drugs against this protein?"],
                ["Suggest an experimental workflow to validate binding hits."],
                ["Compare small molecule vs. biologic approaches for this target."],
            ],
            retry_btn="Retry",
            undo_btn="Undo",
            clear_btn="Clear",
        )

    with gr.Tab("Interaction Dashboard"):
        gr.Markdown("### Drug-Protein Interaction Overview")

        stats_btn = gr.Button("Load Summary Statistics", variant="primary")
        stats_md = gr.Markdown()
        stats_btn.click(load_interaction_stats, outputs=[stats_md])

        gr.Markdown("---\n### Top Interactions by Binding Affinity")

        with gr.Row():
            area_dd = gr.Dropdown(
                choices=THERAPEUTIC_OPTIONS, value="All", label="Therapeutic Area"
            )
            affinity_slider = gr.Number(
                label="Max Binding Affinity (nM)", value=1000,
                info="Lower = stronger binding. Filter to show only strong binders."
            )
            top_btn = gr.Button("Filter", variant="primary")

        top_interactions_md = gr.Markdown()
        top_btn.click(
            load_top_interactions,
            inputs=[area_dd, affinity_slider],
            outputs=[top_interactions_md],
        )

        gr.Markdown("---\n### Interactions for a Specific Protein")
        interact_protein_dd = gr.Dropdown(
            choices=PROTEIN_NAMES, label="Select Protein"
        )
        interact_btn = gr.Button("Show Interactions", variant="secondary")
        protein_interact_md = gr.Markdown()
        interact_btn.click(
            load_protein_interactions,
            inputs=[interact_protein_dd],
            outputs=[protein_interact_md],
        )


port = int(os.environ.get("DATABRICKS_APP_PORT", 8000))
app.launch(server_name="0.0.0.0", server_port=port)
