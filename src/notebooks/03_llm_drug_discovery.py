# Databricks notebook source
# MAGIC %md
# MAGIC # LLM-Powered Drug Discovery Analysis
# MAGIC Uses the Foundation Model API to generate druggability assessments for proteins.
# MAGIC For each protein in a sample, the LLM analyzes:
# MAGIC - Druggability assessment
# MAGIC - Suggested compound classes
# MAGIC - Potential binding site characteristics
# MAGIC - Risk factors and challenges

# COMMAND ----------

# MAGIC %pip install openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import json
import time
from openai import OpenAI
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

dbutils.widgets.text("catalog", "advaitgodbole")
dbutils.widgets.text("schema", "drug_discovery")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Foundation Model API Client

# COMMAND ----------

workspace_url = spark.conf.get("spark.databricks.workspaceUrl")
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

client = OpenAI(
    api_key=token,
    base_url=f"https://{workspace_url}/serving-endpoints"
)

MODEL = "databricks-meta-llama-3-3-70b-instruct"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Protein Data with Features

# COMMAND ----------

proteins_with_features = (
    spark.table(f"{CATALOG}.{SCHEMA}.protein_features")
    .select(
        "protein_id", "name", "gene_name", "sequence",
        "sequence_length", "molecular_weight_kda", "structure_class",
        "function_category", "disease_association",
        "hydrophobicity_index", "isoelectric_point",
        "net_charge_ph7", "aromaticity"
    )
    .limit(50)
    .collect()
)

print(f"Analyzing {len(proteins_with_features)} proteins with LLM")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run LLM Analysis

# COMMAND ----------

SYSTEM_PROMPT = """You are an expert computational pharmacologist and structural biologist.
You analyze protein data to assess druggability and suggest drug discovery strategies.
Always respond with valid JSON matching the requested schema. Be scientifically rigorous
but also practical in your recommendations."""

def build_analysis_prompt(protein):
    seq_preview = protein.sequence[:80] + "..." if len(protein.sequence) > 80 else protein.sequence
    return f"""Analyze this protein target for drug discovery potential.

Protein: {protein.name}
Gene: {protein.gene_name}
Function Category: {protein.function_category}
Disease Association: {protein.disease_association}
Structure Class: {protein.structure_class}
Sequence Length: {protein.sequence_length} residues
Molecular Weight: {protein.molecular_weight_kda} kDa
Hydrophobicity Index: {protein.hydrophobicity_index}
Isoelectric Point: {protein.isoelectric_point}
Net Charge at pH 7.4: {protein.net_charge_ph7}
Aromaticity: {protein.aromaticity}
Sequence Preview: {seq_preview}

Respond with JSON:
{{
  "druggability_score": <float 0-1, where 1 = highly druggable>,
  "druggability_rationale": "<2-3 sentence explanation>",
  "suggested_compound_classes": ["<class1>", "<class2>", "<class3>"],
  "binding_site_characteristics": "<description of likely binding pocket features>",
  "recommended_assay_types": ["<assay1>", "<assay2>"],
  "risk_factors": ["<risk1>", "<risk2>"],
  "priority_level": "<High|Medium|Low>"
}}"""


results = []
for i, protein in enumerate(proteins_with_features):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_analysis_prompt(protein)},
            ],
            max_tokens=800,
            temperature=0.3,
        )

        raw_text = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]
            raw_text = raw_text.strip()

        analysis = json.loads(raw_text)

        results.append({
            "protein_id": protein.protein_id,
            "name": protein.name,
            "gene_name": protein.gene_name,
            "disease_association": protein.disease_association,
            "druggability_score": float(analysis.get("druggability_score", 0.5)),
            "druggability_rationale": analysis.get("druggability_rationale", ""),
            "suggested_compound_classes": json.dumps(analysis.get("suggested_compound_classes", [])),
            "binding_site_characteristics": analysis.get("binding_site_characteristics", ""),
            "recommended_assay_types": json.dumps(analysis.get("recommended_assay_types", [])),
            "risk_factors": json.dumps(analysis.get("risk_factors", [])),
            "priority_level": analysis.get("priority_level", "Medium"),
            "llm_raw_response": raw_text,
        })

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(proteins_with_features)} proteins")

    except Exception as e:
        print(f"Error analyzing {protein.protein_id} ({protein.name}): {e}")
        results.append({
            "protein_id": protein.protein_id,
            "name": protein.name,
            "gene_name": protein.gene_name,
            "disease_association": protein.disease_association,
            "druggability_score": 0.0,
            "druggability_rationale": f"Analysis failed: {str(e)}",
            "suggested_compound_classes": "[]",
            "binding_site_characteristics": "",
            "recommended_assay_types": "[]",
            "risk_factors": "[]",
            "priority_level": "Unknown",
            "llm_raw_response": "",
        })

    # Rate limiting
    time.sleep(0.5)

print(f"\nCompleted: {len(results)} analyses")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save LLM Analysis Results

# COMMAND ----------

from pyspark.sql.types import DoubleType

analysis_schema = StructType([
    StructField("protein_id", StringType(), False),
    StructField("name", StringType(), False),
    StructField("gene_name", StringType(), False),
    StructField("disease_association", StringType(), True),
    StructField("druggability_score", DoubleType(), True),
    StructField("druggability_rationale", StringType(), True),
    StructField("suggested_compound_classes", StringType(), True),
    StructField("binding_site_characteristics", StringType(), True),
    StructField("recommended_assay_types", StringType(), True),
    StructField("risk_factors", StringType(), True),
    StructField("priority_level", StringType(), True),
    StructField("llm_raw_response", StringType(), True),
])

analysis_df = spark.createDataFrame(results, schema=analysis_schema)
analysis_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.llm_protein_analysis")
print(f"Wrote {analysis_df.count()} LLM analysis rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.llm_protein_analysis")
    .select(
        "protein_id", "name", "gene_name", "disease_association",
        "druggability_score", "priority_level", "druggability_rationale"
    )
    .orderBy(F.desc("druggability_score"))
    .limit(20)
)
