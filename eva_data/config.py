# Evaluation QA dataset generation configuration

# Question count configuration for each type
QUESTION_COUNTS = {
    1: 50,  # What are the marker metabolites for a disease
    2: 50,  # What disease might be indicated by xx metabolite with xx concentration (abnormal concentration)
    3: 50,  # Given xx metabolite xx concentration, what additional compounds should be tested if suspecting a disease (abnormal concentration)
    4: 50,  # Normal and abnormal concentrations of a metabolite
    5: 50,  # What disease might be indicated by xx metabolite xx concentration (abnormal concentration) [Synonym used]
    6: 50,  # Given xx metabolite xx concentration, what additional compounds should be tested if suspecting a disease (abnormal concentration) [Synonym used]
    7: 50   # Normal and abnormal concentrations of a metabolite [Synonym used]
}

# Data directory path
DATA_DIR = "./data/ms-tree"

# Output file path
OUTPUT_FILE = "./eva_data/generated_questions.json"

# Random seed
RANDOM_SEED = 42

# Question type descriptions
QUESTION_TYPE_DESCRIPTIONS = {
    1: "What are the marker metabolites for a disease",
    2: "What disease might be indicated by xx metabolite with xx concentration (abnormal concentration)",
    3: "Given xx metabolite xx concentration, what additional compounds should be tested if suspecting a disease (abnormal concentration)",
    4: "Normal and abnormal concentrations of a metabolite",
    5: "What disease might be indicated by xx metabolite xx concentration (abnormal concentration) [Synonym used]",
    6: "Given xx metabolite xx concentration, what additional compounds should be tested if suspecting a disease (abnormal concentration) [Synonym used]",
    7: "Normal and abnormal concentrations of a metabolite [Synonym used]"
} 