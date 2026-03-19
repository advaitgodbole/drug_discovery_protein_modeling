# Databricks notebook source
# MAGIC %md
# MAGIC # Drug Discovery - Synthetic Data Generation
# MAGIC Generates 4 tables with biologically plausible synthetic data:
# MAGIC - `proteins` (500 rows) - Protein sequences with metadata
# MAGIC - `compounds` (1000 rows) - Drug compounds with molecular properties
# MAGIC - `interactions` (3000 rows) - Protein-compound binding data
# MAGIC - `experiment_results` (5000 rows) - Lab experiment outcomes

# COMMAND ----------

# MAGIC %pip install faker
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import random
import numpy as np
from datetime import datetime, timedelta
from faker import Faker
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType,
    BooleanType, DateType, ArrayType
)

fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

dbutils.widgets.text("catalog", "advaitgodbole")
dbutils.widgets.text("schema", "drug_discovery")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Protein Reference Data

# COMMAND ----------

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_WEIGHTS = {
    "A": 89.1, "C": 121.2, "D": 133.1, "E": 147.1, "F": 165.2,
    "G": 75.0, "H": 155.2, "I": 131.2, "K": 146.2, "L": 131.2,
    "M": 149.2, "N": 132.1, "P": 115.1, "Q": 146.2, "R": 174.2,
    "S": 105.1, "T": 119.1, "V": 117.1, "W": 204.2, "Y": 181.2,
}

PROTEIN_NAMES = [
    ("Tumor Necrosis Factor Alpha", "TNF", "Signaling", "Cancer"),
    ("Epidermal Growth Factor Receptor", "EGFR", "Receptor", "Cancer"),
    ("Breast Cancer Type 1 Susceptibility", "BRCA1", "Enzyme", "Cancer"),
    ("Vascular Endothelial Growth Factor A", "VEGFA", "Signaling", "Cancer"),
    ("B-Raf Proto-Oncogene", "BRAF", "Enzyme", "Cancer"),
    ("Programmed Death-Ligand 1", "CD274", "Receptor", "Cancer"),
    ("Human Epidermal Growth Factor Receptor 2", "ERBB2", "Receptor", "Cancer"),
    ("Cyclin-Dependent Kinase 4", "CDK4", "Enzyme", "Cancer"),
    ("Phosphatidylinositol 3-Kinase Alpha", "PIK3CA", "Enzyme", "Cancer"),
    ("Mitogen-Activated Protein Kinase 1", "MAPK1", "Enzyme", "Cancer"),
    ("Beta-Amyloid Precursor Protein", "APP", "Structural", "Alzheimer's"),
    ("Presenilin-1", "PSEN1", "Enzyme", "Alzheimer's"),
    ("Tau Protein", "MAPT", "Structural", "Alzheimer's"),
    ("Apolipoprotein E", "APOE", "Transporter", "Alzheimer's"),
    ("Beta-Secretase 1", "BACE1", "Enzyme", "Alzheimer's"),
    ("Acetylcholinesterase", "ACHE", "Enzyme", "Alzheimer's"),
    ("Gamma-Secretase Activating Protein", "GSAP", "Enzyme", "Alzheimer's"),
    ("Insulin Receptor", "INSR", "Receptor", "Diabetes"),
    ("Glucagon-Like Peptide 1 Receptor", "GLP1R", "Receptor", "Diabetes"),
    ("Sodium-Glucose Co-Transporter 2", "SLC5A2", "Transporter", "Diabetes"),
    ("Peroxisome Proliferator-Activated Receptor Gamma", "PPARG", "Receptor", "Diabetes"),
    ("Dipeptidyl Peptidase 4", "DPP4", "Enzyme", "Diabetes"),
    ("AMP-Activated Protein Kinase", "PRKAA1", "Enzyme", "Diabetes"),
    ("Angiotensin-Converting Enzyme", "ACE", "Enzyme", "Cardiovascular"),
    ("Angiotensin II Receptor Type 1", "AGTR1", "Receptor", "Cardiovascular"),
    ("HMG-CoA Reductase", "HMGCR", "Enzyme", "Cardiovascular"),
    ("Proprotein Convertase Subtilisin Kexin 9", "PCSK9", "Enzyme", "Cardiovascular"),
    ("Beta-1 Adrenergic Receptor", "ADRB1", "Receptor", "Cardiovascular"),
    ("Calcium Channel Voltage-Dependent L Type", "CACNA1C", "Transporter", "Cardiovascular"),
    ("Sodium Channel Protein Type 5 Alpha", "SCN5A", "Transporter", "Cardiovascular"),
    ("HIV-1 Protease", "HIV1PR", "Enzyme", "Infectious"),
    ("Reverse Transcriptase", "RT", "Enzyme", "Infectious"),
    ("Neuraminidase", "NA", "Enzyme", "Infectious"),
    ("RNA-Dependent RNA Polymerase", "RDRP", "Enzyme", "Infectious"),
    ("Main Protease SARS-CoV-2", "MPRO", "Enzyme", "Infectious"),
    ("Hemagglutinin", "HA", "Structural", "Infectious"),
    ("Interleukin-6", "IL6", "Signaling", "Autoimmune"),
    ("Tumor Necrosis Factor Receptor 1", "TNFR1", "Receptor", "Autoimmune"),
    ("Janus Kinase 1", "JAK1", "Enzyme", "Autoimmune"),
    ("Janus Kinase 2", "JAK2", "Enzyme", "Autoimmune"),
    ("Bruton Tyrosine Kinase", "BTK", "Enzyme", "Autoimmune"),
    ("Interleukin-17A", "IL17A", "Signaling", "Autoimmune"),
    ("Sphingosine 1-Phosphate Receptor 1", "S1PR1", "Receptor", "Autoimmune"),
    ("Cyclooxygenase-2", "PTGS2", "Enzyme", "Autoimmune"),
    ("Phosphodiesterase Type 5", "PDE5A", "Enzyme", "Cardiovascular"),
    ("Mu-Opioid Receptor", "OPRM1", "Receptor", "Cancer"),
    ("Dopamine Receptor D2", "DRD2", "Receptor", "Alzheimer's"),
    ("Serotonin Transporter", "SLC6A4", "Transporter", "Alzheimer's"),
    ("Gamma-Aminobutyric Acid Receptor A", "GABRA1", "Receptor", "Alzheimer's"),
    ("Voltage-Gated Sodium Channel Nav1.7", "SCN9A", "Transporter", "Cancer"),
]

STRUCTURE_CLASSES = ["Alpha-helix", "Beta-sheet", "Alpha-Beta", "Disordered"]
ORGANISMS = ["Homo sapiens"] * 85 + ["Mus musculus"] * 5 + ["Rattus norvegicus"] * 3 + \
            ["SARS-CoV-2"] * 3 + ["HIV-1"] * 2 + ["Influenza A"] * 2


def generate_protein_sequence(length):
    helix_bias = "AELM"
    sheet_bias = "VIY"
    weights = []
    for aa in AMINO_ACIDS:
        if aa in helix_bias:
            weights.append(1.3)
        elif aa in sheet_bias:
            weights.append(1.1)
        else:
            weights.append(1.0)
    total = sum(weights)
    weights = [w / total for w in weights]
    return "".join(random.choices(AMINO_ACIDS, weights=weights, k=length))


def estimate_mw(sequence):
    return sum(AA_WEIGHTS.get(aa, 110.0) for aa in sequence) / 1000.0

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Proteins Table

# COMMAND ----------

proteins_data = []
for i in range(500):
    if i < len(PROTEIN_NAMES):
        name, gene, func_cat, disease = PROTEIN_NAMES[i]
    else:
        disease = random.choice(["Cancer", "Alzheimer's", "Diabetes", "Cardiovascular", "Infectious", "Autoimmune"])
        func_cat = random.choice(["Enzyme", "Receptor", "Transporter", "Structural", "Signaling"])
        gene = fake.lexify(text="????", letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ").upper()
        name = f"{fake.word().capitalize()} {func_cat} {fake.word().capitalize()}"

    seq_length = int(np.random.lognormal(mean=5.8, sigma=0.6))
    seq_length = max(50, min(seq_length, 2000))
    sequence = generate_protein_sequence(seq_length)
    mw = estimate_mw(sequence)
    organism = random.choice(ORGANISMS)
    structure = random.choice(STRUCTURE_CLASSES)
    pdb_id = fake.lexify(text="?????", letters="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")[:4]

    proteins_data.append({
        "protein_id": f"PRT-{i+1:05d}",
        "name": name,
        "gene_name": gene,
        "organism": organism,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "molecular_weight_kda": round(mw, 2),
        "structure_class": structure,
        "function_category": func_cat,
        "disease_association": disease,
        "pdb_id": pdb_id,
    })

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

proteins_df = spark.createDataFrame(proteins_data, schema=proteins_schema)
proteins_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.proteins")
print(f"Wrote {proteins_df.count()} proteins")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Compounds Table

# COMMAND ----------

TARGET_CLASSES = [
    "Kinase Inhibitor", "GPCR Modulator", "Protease Inhibitor",
    "Ion Channel Blocker", "Nuclear Receptor Agonist", "Enzyme Inhibitor",
    "Immunomodulator", "Antibody Conjugate", "PDE Inhibitor", "Transporter Inhibitor",
]

THERAPEUTIC_AREAS = {
    "Cancer": ["Oncology"],
    "Alzheimer's": ["Neurology"],
    "Diabetes": ["Endocrinology"],
    "Cardiovascular": ["Cardiology"],
    "Infectious": ["Infectious Disease"],
    "Autoimmune": ["Immunology"],
}

DEV_PHASES = ["Preclinical"] * 40 + ["Phase I"] * 20 + ["Phase II"] * 15 + \
             ["Phase III"] * 10 + ["Approved"] * 12 + ["Withdrawn"] * 3

SMILES_FRAGMENTS = [
    "c1ccccc1", "C(=O)O", "N", "O", "CC", "C=C", "C#N",
    "c1ccncc1", "C(=O)N", "S", "F", "Cl", "Br", "OC",
    "c1ccc2ccccc2c1", "C1CCCCC1", "C1CCNCC1", "C1CCOCC1",
    "c1cnc2ccccc2n1", "NC(=O)", "C(F)(F)F", "OC(=O)",
]

DRUG_PREFIXES = [
    "Aba", "Beva", "Cetu", "Dasa", "Erlo", "Gefi", "Ibru",
    "Lapa", "Nira", "Ola", "Palbo", "Ribo", "Sora", "Tramet",
    "Vene", "Afa", "Cabo", "Dara", "Enza", "Furo", "Gilte",
    "Ixaz", "Lenv", "Nivo", "Obin", "Pemb", "Ruxa", "Suni",
    "Tuca", "Vori", "Axic", "Bort", "Criz", "Dexa", "Etop",
]

DRUG_SUFFIXES = [
    "tinib", "mab", "ciclib", "nib", "zumab", "lib", "stat",
    "pril", "sartan", "dipine", "lol", "vir", "cin", "mycin",
    "zole", "fenac", "parin", "xaban", "gliptin", "tide",
]


def generate_smiles():
    n_frags = random.randint(2, 5)
    frags = random.choices(SMILES_FRAGMENTS, k=n_frags)
    return "".join(frags)


compounds_data = []
for i in range(1000):
    prefix = random.choice(DRUG_PREFIXES)
    suffix = random.choice(DRUG_SUFFIXES)
    name = f"{prefix}{suffix}-{random.randint(100, 999)}"

    mw = float(np.random.lognormal(mean=5.8, sigma=0.3))
    mw = max(150.0, min(mw, 1200.0))
    logp = float(np.random.normal(2.5, 1.5))
    logp = max(-2.0, min(logp, 7.0))

    # Lipinski-inspired ranges
    h_donors = max(0, int(np.random.poisson(1.5)))
    h_acceptors = max(0, int(np.random.poisson(4.0)))

    target_class = random.choice(TARGET_CLASSES)
    phase = random.choice(DEV_PHASES)
    area_key = random.choice(list(THERAPEUTIC_AREAS.keys()))
    therapeutic_area = random.choice(THERAPEUTIC_AREAS[area_key])

    compounds_data.append({
        "compound_id": f"CPD-{i+1:05d}",
        "name": name,
        "smiles": generate_smiles(),
        "molecular_weight": round(mw, 2),
        "logp": round(logp, 2),
        "num_h_donors": h_donors,
        "num_h_acceptors": h_acceptors,
        "target_class": target_class,
        "development_phase": phase,
        "therapeutic_area": therapeutic_area,
    })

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

compounds_df = spark.createDataFrame(compounds_data, schema=compounds_schema)
compounds_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.compounds")
print(f"Wrote {compounds_df.count()} compounds")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Interactions Table

# COMMAND ----------

INTERACTION_TYPES = ["Inhibitor", "Agonist", "Antagonist", "Allosteric Modulator"]
EXPERIMENTAL_METHODS = ["SPR", "ITC", "Fluorescence Polarization", "Radioligand Binding",
                        "FRET", "AlphaScreen", "TR-FRET"]

protein_ids = [p["protein_id"] for p in proteins_data]
compound_ids = [c["compound_id"] for c in compounds_data]

interactions_data = []
used_pairs = set()
for i in range(3000):
    while True:
        pid = random.choice(protein_ids)
        cid = random.choice(compound_ids)
        pair = (pid, cid)
        if pair not in used_pairs:
            used_pairs.add(pair)
            break

    # Binding affinity: lower = stronger (log-normal, mostly 1-10000 nM range)
    binding = float(np.random.lognormal(mean=5.0, sigma=2.0))
    binding = max(0.01, min(binding, 100000.0))

    selectivity = float(np.random.beta(2, 5))

    interactions_data.append({
        "interaction_id": f"INT-{i+1:05d}",
        "protein_id": pid,
        "compound_id": cid,
        "binding_affinity_nm": round(binding, 3),
        "interaction_type": random.choice(INTERACTION_TYPES),
        "selectivity_score": round(selectivity, 4),
        "experimental_method": random.choice(EXPERIMENTAL_METHODS),
    })

interactions_schema = StructType([
    StructField("interaction_id", StringType(), False),
    StructField("protein_id", StringType(), False),
    StructField("compound_id", StringType(), False),
    StructField("binding_affinity_nm", DoubleType(), False),
    StructField("interaction_type", StringType(), False),
    StructField("selectivity_score", DoubleType(), False),
    StructField("experimental_method", StringType(), False),
])

interactions_df = spark.createDataFrame(interactions_data, schema=interactions_schema)
interactions_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.interactions")
print(f"Wrote {interactions_df.count()} interactions")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Experiment Results Table

# COMMAND ----------

CELL_LINES = ["HeLa", "HEK293", "MCF7", "A549", "Jurkat", "U2OS",
              "K562", "SH-SY5Y", "Caco-2", "MDCK", "CHO", "Vero"]

EXPERIMENT_NOTES = [
    "Standard assay conditions, 37C, 5% CO2",
    "Repeated in triplicate, low variance observed",
    "Dose-response curve showed steep Hill slope",
    "Moderate cytotoxicity at highest concentration",
    "No significant off-target effects detected",
    "Time-dependent inhibition observed",
    "Reversible binding confirmed by washout experiment",
    "Synergistic effect when combined with reference compound",
    "Competitive binding mechanism confirmed",
    "Non-competitive inhibition pattern detected",
    "Cell viability >90% at therapeutic concentrations",
    "Selectivity window >100-fold over related targets",
    "Metabolic stability acceptable for oral dosing",
    "Plasma protein binding: 85-95%",
    "Caco-2 permeability suggests good oral absorption",
]

interaction_ids = [x["interaction_id"] for x in interactions_data]

END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=365)

experiments_data = []
for i in range(5000):
    iid = random.choice(interaction_ids)
    days_offset = random.randint(0, 365)
    exp_date = (START_DATE + timedelta(days=days_offset)).date()

    # IC50 and EC50 correlated with binding affinity
    ic50 = float(np.random.lognormal(mean=5.5, sigma=1.8))
    ic50 = max(0.1, min(ic50, 50000.0))
    ec50 = float(np.random.lognormal(mean=5.0, sigma=1.5))
    ec50 = max(0.1, min(ec50, 50000.0))

    efficacy = float(np.random.beta(5, 2) * 100)
    toxicity = random.random() < 0.15

    experiments_data.append({
        "experiment_id": f"EXP-{i+1:06d}",
        "interaction_id": iid,
        "experiment_date": exp_date,
        "ic50_nm": round(ic50, 2),
        "ec50_nm": round(ec50, 2),
        "cell_line": random.choice(CELL_LINES),
        "efficacy_pct": round(efficacy, 1),
        "toxicity_flag": toxicity,
        "notes": random.choice(EXPERIMENT_NOTES),
    })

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

experiments_df = spark.createDataFrame(experiments_data, schema=experiments_schema)
experiments_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.experiment_results")
print(f"Wrote {experiments_df.count()} experiment results")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

for table in ["proteins", "compounds", "interactions", "experiment_results"]:
    count = spark.table(f"{CATALOG}.{SCHEMA}.{table}").count()
    print(f"{CATALOG}.{SCHEMA}.{table}: {count} rows")
