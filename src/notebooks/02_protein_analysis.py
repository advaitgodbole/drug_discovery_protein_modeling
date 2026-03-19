# Databricks notebook source
# MAGIC %md
# MAGIC # Protein Sequence Analysis
# MAGIC Computes biophysical features from protein sequences:
# MAGIC - Amino acid composition
# MAGIC - Kyte-Doolittle hydrophobicity index
# MAGIC - Estimated isoelectric point
# MAGIC - Sequence complexity (Shannon entropy)
# MAGIC - Charge at physiological pH

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, MapType
)
import math

dbutils.widgets.text("catalog", "advaitgodbole")
dbutils.widgets.text("schema", "drug_discovery")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Biophysical Constants

# COMMAND ----------

KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

AA_PK_VALUES = {
    "D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07,
    "H": 6.00, "K": 10.53, "R": 12.48,
}
PK_NH2 = 9.69
PK_COOH = 2.34

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Analysis UDFs

# COMMAND ----------

@F.udf(DoubleType())
def hydrophobicity_index(sequence):
    """Average Kyte-Doolittle hydrophobicity across the sequence."""
    if not sequence or len(sequence) == 0:
        return 0.0
    total = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence)
    return float(round(total / len(sequence), 4))


@F.udf(DoubleType())
def isoelectric_point(sequence):
    """Estimate pI by bisection method on the Henderson-Hasselbalch charge equation."""
    if not sequence:
        return 7.0

    aa_counts = {}
    for aa in sequence:
        aa_counts[aa] = aa_counts.get(aa, 0) + 1

    def charge_at_ph(ph):
        pos = 10 ** (PK_NH2 - ph) / (10 ** (PK_NH2 - ph) + 1)
        neg = -10 ** (ph - PK_COOH) / (10 ** (ph - PK_COOH) + 1)

        for aa, pk in AA_PK_VALUES.items():
            count = aa_counts.get(aa, 0)
            if count == 0:
                continue
            if aa in ("K", "R", "H"):
                pos += count * 10 ** (pk - ph) / (10 ** (pk - ph) + 1)
            else:
                neg -= count * 10 ** (ph - pk) / (10 ** (ph - pk) + 1)
        return pos + neg

    low, high = 0.0, 14.0
    for _ in range(100):
        mid = (low + high) / 2.0
        c = charge_at_ph(mid)
        if c > 0:
            low = mid
        else:
            high = mid
    return float(round((low + high) / 2.0, 2))


@F.udf(DoubleType())
def sequence_complexity(sequence):
    """Shannon entropy of amino acid composition (normalized 0-1)."""
    if not sequence or len(sequence) == 0:
        return 0.0

    counts = {}
    for aa in sequence:
        counts[aa] = counts.get(aa, 0) + 1

    n = len(sequence)
    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / n
            entropy -= p * math.log2(p)

    max_entropy = math.log2(min(20, len(counts)))
    if max_entropy == 0:
        return 0.0
    return float(round(entropy / max_entropy, 4))


@F.udf(DoubleType())
def net_charge_ph7(sequence):
    """Estimated net charge at physiological pH (7.4)."""
    if not sequence:
        return 0.0

    charge = 0.0
    for aa in sequence:
        if aa in ("K", "R"):
            charge += 1.0
        elif aa == "H":
            charge += 0.1
        elif aa in ("D", "E"):
            charge -= 1.0
    return float(round(charge, 1))


@F.udf(StringType())
def aa_composition_json(sequence):
    """Return JSON string of amino acid percentage composition."""
    import json
    if not sequence:
        return "{}"

    counts = {}
    for aa in AMINO_ACIDS:
        counts[aa] = 0
    for aa in sequence:
        if aa in counts:
            counts[aa] += 1

    n = len(sequence)
    pcts = {aa: round(count / n * 100, 2) for aa, count in counts.items()}
    return json.dumps(pcts)


@F.udf(DoubleType())
def aromaticity(sequence):
    """Fraction of aromatic residues (F, W, Y)."""
    if not sequence or len(sequence) == 0:
        return 0.0
    aromatic_count = sum(1 for aa in sequence if aa in "FWY")
    return float(round(aromatic_count / len(sequence), 4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run Analysis

# COMMAND ----------

proteins_df = spark.table(f"{CATALOG}.{SCHEMA}.proteins")

features_df = (
    proteins_df
    .select(
        "protein_id",
        "name",
        "gene_name",
        "sequence",
        "sequence_length",
        "molecular_weight_kda",
        "structure_class",
        "function_category",
        "disease_association",
    )
    .withColumn("hydrophobicity_index", hydrophobicity_index(F.col("sequence")))
    .withColumn("isoelectric_point", isoelectric_point(F.col("sequence")))
    .withColumn("sequence_complexity", sequence_complexity(F.col("sequence")))
    .withColumn("net_charge_ph7", net_charge_ph7(F.col("sequence")))
    .withColumn("aromaticity", aromaticity(F.col("sequence")))
    .withColumn("aa_composition", aa_composition_json(F.col("sequence")))
)

features_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.protein_features")
print(f"Wrote {features_df.count()} protein feature rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview Results

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.protein_features")
    .select(
        "protein_id", "name", "gene_name", "sequence_length",
        "hydrophobicity_index", "isoelectric_point",
        "sequence_complexity", "net_charge_ph7", "aromaticity"
    )
    .limit(20)
)
