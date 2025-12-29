import json
import random
import os
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict

# -----------------------------------------------------------------------------
# Configuration part: Import if config.py exists, otherwise use default values
# -----------------------------------------------------------------------------
try:
    from config import QUESTION_COUNTS, DATA_DIR, OUTPUT_FILE, RANDOM_SEED, QUESTION_TYPE_DESCRIPTIONS
except ImportError:
    DATA_DIR = "./data"
    OUTPUT_FILE = "generated_questions.json"
    RANDOM_SEED = 42
    QUESTION_COUNTS = {1: 50, 2: 50, 3: 50, 4: 50, 5: 50, 6: 50, 7: 50}
    QUESTION_TYPE_DESCRIPTIONS = {}

class QuestionGenerator:
    def __init__(self, data_dir: str = DATA_DIR):
        """Initialize question generator"""
        self.data_dir = data_dir
        self.tree_structure = []
        self.raw_data = {}
        self.synonyms_mapping = {}
        self.disease_metabolite_mapping = defaultdict(list)
        self.metabolite_concentration_mapping = defaultdict(list)
        self.normal_concentrations = []
        self.abnormal_concentrations = []
        
        # Set random seed
        random.seed(RANDOM_SEED)
        
    def load_data(self):
        """Load all data files"""
        print("Loading tree structure...")
        try:
            with open(os.path.join(self.data_dir, "tree_structure.json"), 'r', encoding='utf-8') as f:
                self.tree_structure = json.load(f)
            
            print("Loading raw data...")
            with open(os.path.join(self.data_dir, "raw_data.json"), 'r', encoding='utf-8') as f:
                raw_data_list = json.load(f)
                for item in raw_data_list:
                    self.raw_data[item['id']] = item
                    
            print("Loading synonyms mapping...")
            with open(os.path.join(self.data_dir, "synonyms_mapping.json"), 'r', encoding='utf-8') as f:
                synonyms_list = json.load(f)
                for item in synonyms_list:
                    self.synonyms_mapping[item['id']] = item['synonyms']
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            return

        print("Building mappings...")
        self._build_mappings()
        
    def _build_mappings(self):
        """Build disease-metabolite-concentration mappings"""
        for disease_node in self.tree_structure:
            disease_id = disease_node['id']
            disease_name = self.raw_data.get(disease_id, {}).get('name', f'Disease_{disease_id}')
            
            for metabolite_node in disease_node.get('child', []):
                metabolite_id = metabolite_node['id']
                metabolite_name = self.raw_data.get(metabolite_id, {}).get('name', f'Metabolite_{metabolite_id}')
                
                # Record disease-metabolite relationship
                self.disease_metabolite_mapping[disease_id].append({
                    'id': metabolite_id,
                    'name': metabolite_name,
                    'disease_id': disease_id,
                    'disease_name': disease_name
                })
                
                # Process concentration information
                for concentration_node in metabolite_node.get('child', []):
                    concentration_id = concentration_node['id']
                    concentration_data = self.raw_data.get(concentration_id, {})
                    
                    if concentration_data:
                        concentration_info = {
                            'id': concentration_id,
                            'type': concentration_data.get('type'),
                            'biospecimen': concentration_data.get('biospecimen'),
                            'concentration_value': concentration_data.get('concentration_value'),
                            'concentration_units': concentration_data.get('concentration_units'),
                            'metabolite_id': metabolite_id,
                            'metabolite_name': metabolite_name,
                            'disease_id': disease_id,
                            'disease_name': disease_name,
                            'subject_age': concentration_data.get('subject_age'),
                            'subject_sex': concentration_data.get('subject_sex'),
                            'subject_condition': concentration_data.get('subject_condition'),
                            "patient_age": concentration_data.get('patient_age'),
                            "patient_sex": concentration_data.get('patient_sex'),
                            "patient_information": concentration_data.get('patient_information')
                        }
                        
                        self.metabolite_concentration_mapping[metabolite_id].append(concentration_info)
                        
                        # Classify normal and abnormal concentrations
                        if concentration_data.get('type') == 'normal':
                            self.normal_concentrations.append(concentration_info)
                        elif concentration_data.get('type') == 'abnormal':
                            self.abnormal_concentrations.append(concentration_info)
    
    def get_random_synonym(self, metabolite_id: int) -> str:
        """Get random synonym for a metabolite"""
        synonyms = self.synonyms_mapping.get(metabolite_id, [])
        if synonyms:
            return random.choice(synonyms)
        return self.raw_data.get(metabolite_id, {}).get('name', f'Metabolite_{metabolite_id}')

    # -------------------------------------------------------------------------
    # Question generation functions (all use shuffle + for loop, without replacement, no duplicates)
    # -------------------------------------------------------------------------

    def generate_question_1(self, count: int) -> List[Dict]:
        """Type 1: What are the marker metabolites for a disease"""
        questions = []
        diseases = list(self.disease_metabolite_mapping.keys())
        if not diseases:
            return questions
        
        candidates = diseases.copy()
        random.shuffle(candidates)
        
        for disease_id in candidates:
            if len(questions) >= count: break
            
            disease_name = self.raw_data.get(disease_id, {}).get('name', f'Disease_{disease_id}')
            metabolites = self.disease_metabolite_mapping[disease_id]
            
            if metabolites:
                all_names = list(set([m['name'] for m in metabolites]))
                question = f"What metabolites are associated with {disease_name}?"
                answer = ", ".join(all_names)

                questions.append({
                    'type': 1,
                    'question': question,
                    'answer': answer,
                    'disease_id': disease_id,
                    'disease_name': disease_name,
                })
        return questions

    def generate_question_2(self, count: int) -> List[Dict]:
        """Type 2: What disease might be indicated by xx metabolite with xx concentration (abnormal concentration)"""
        questions = []
        if not self.abnormal_concentrations:
            return questions
        
        candidates = self.abnormal_concentrations.copy()
        random.shuffle(candidates)
        
        for concentration in candidates:
            if len(questions) >= count: break
                
            metabolite_name = concentration['metabolite_name']
            disease_name = concentration['disease_name']
            biospecimen = concentration['biospecimen']
            value = concentration['concentration_value']
            units = concentration['concentration_units']
            patient_age = concentration['patient_age']
            patient_sex = concentration['patient_sex']

            condition_parts = []
            if patient_sex: condition_parts.append(f"{patient_sex}")
            if patient_age: condition_parts.append(f"{patient_age}")
            condition_text = ", ".join(condition_parts) if condition_parts else "a patient"

            if value and units:
                question = (
                    f"In {condition_text}, what disease might be indicated by "
                    f"{metabolite_name} concentration of {value} {units} in {biospecimen}?"
                )
            else:
                question = (
                    f"In {condition_text}, what disease might be indicated by "
                    f"abnormal {metabolite_name} concentration in {biospecimen}?"
                )

            answer = disease_name
            
            questions.append({
                'type': 2,
                'question': question,
                'answer': answer,
                'metabolite_id': concentration['metabolite_id'],
                'metabolite_name': metabolite_name,
                'disease_id': concentration['disease_id'],
                'disease_name': disease_name,
                'concentration_type': 'abnormal',
                'biospecimen': biospecimen
            })
        return questions

    def generate_question_3(self, count: int) -> List[Dict]:
        """Type 3: Given xx metabolite xx concentration, what additional compounds should be tested if suspecting a disease (abnormal concentration)"""
        questions = []
        if not self.abnormal_concentrations:
            return questions
        
        candidates = self.abnormal_concentrations.copy()
        random.shuffle(candidates)
        
        for concentration in candidates:
            if len(questions) >= count: break
                
            metabolite_name = concentration['metabolite_name']
            disease_name = concentration['disease_name']
            biospecimen = concentration['biospecimen']

            other_metabolites = []
            for other_conc in self.abnormal_concentrations:
                if (other_conc['disease_id'] == concentration['disease_id'] and 
                    other_conc['metabolite_id'] != concentration['metabolite_id']):
                    other_metabolites.append(other_conc['metabolite_name'])
            
            unique_others = list(set(other_metabolites))
            
            if unique_others:
                question = f"Given abnormal {metabolite_name} concentration in {biospecimen}, what additional compounds should be tested when suspecting {disease_name}?"
                answer_str = ", ".join(unique_others)
                
                questions.append({
                    'type': 3,
                    'question': question,
                    'answer': answer_str,
                    'metabolite_id': concentration['metabolite_id'],
                    'metabolite_name': metabolite_name,
                    'disease_id': concentration['disease_id'],
                    'disease_name': disease_name,
                    'concentration_type': 'abnormal',
                    'biospecimen': biospecimen,
                    'additional_compounds': unique_others 
                })
        return questions

    def generate_question_4(self, count: int) -> List[Dict]:
        """Type 4: [Grouped and Deduplicated] Normal and abnormal concentrations of a metabolite"""
        questions = []
        metabolites = list(self.metabolite_concentration_mapping.keys())
        if not metabolites:
            return questions
        
        candidates = metabolites.copy()
        random.shuffle(candidates)
        
        for metabolite_id in candidates:
            if len(questions) >= count: break
                
            metabolite_name = self.raw_data.get(metabolite_id, {}).get('name', f'Metabolite_{metabolite_id}')
            concentrations = self.metabolite_concentration_mapping[metabolite_id]
            
            seen_conc_ids = set()
            abnormal_groups = defaultdict(set)
            normal_values = set()
            has_normal = False
            has_abnormal = False
            
            for conc in concentrations:
                c_id = conc['id']
                if c_id in seen_conc_ids:
                    continue
                seen_conc_ids.add(c_id)
                
                val = conc.get('concentration_value')
                unit = conc.get('concentration_units')
                bio = conc.get('biospecimen')
                c_type = conc.get('type')
                
                if not val or not unit:
                    continue
                
                value_key = f"{val} {unit} in {bio}"
                
                if c_type == 'normal':
                    normal_values.add(value_key)
                    has_normal = True
                elif c_type == 'abnormal':
                    dis_name = conc.get('disease_name', 'Unknown Condition')
                    abnormal_groups[value_key].add(dis_name)
                    has_abnormal = True
            
            if has_normal and has_abnormal:
                question = f"What are the normal and abnormal concentration ranges for {metabolite_name}?"
                
                normal_str = "Normal: " + "; ".join(sorted(list(normal_values)))
                
                abnormal_parts = []
                for val_key, diseases in abnormal_groups.items():
                    diseases_str = ", ".join(sorted(list(diseases)))
                    abnormal_parts.append(f"{val_key}")
                
                abnormal_str = "Abnormal: " + "; ".join(abnormal_parts)
                answer = f"{normal_str}\n{abnormal_str}"

                questions.append({
                    'type': 4,
                    'question': question,
                    'answer': answer,
                    'metabolite_id': metabolite_id,
                    'metabolite_name': metabolite_name,
                })
        return questions

    def generate_question_5(self, count: int) -> List[Dict]:
        """Type 5: What disease might be indicated by xx metabolite xx concentration (abnormal concentration) [Synonym used]"""
        questions = []
        if not self.abnormal_concentrations:
            return questions
        
        candidates = self.abnormal_concentrations.copy()
        random.shuffle(candidates)
        
        for concentration in candidates:
            if len(questions) >= count: break
                
            metabolite_id = concentration['metabolite_id']
            metabolite_synonym = self.get_random_synonym(metabolite_id)
            disease_name = concentration['disease_name']
            biospecimen = concentration['biospecimen']
            value = concentration['concentration_value']
            units = concentration['concentration_units']
            patient_age = concentration['patient_age']
            patient_sex = concentration['patient_sex']

            condition_parts = []
            if patient_sex: condition_parts.append(patient_sex)
            if patient_age: condition_parts.append(patient_age)
            condition_text = ", ".join(condition_parts) if condition_parts else "a patient"

            if value and units:
                question = (
                    f"In {condition_text}, what disease might be indicated by "
                    f"{metabolite_synonym} concentration of {value} {units} in {biospecimen}?"
                )
            else:
                question = (
                    f"In {condition_text}, what disease might be indicated by "
                    f"abnormal {metabolite_synonym} concentration in {biospecimen}?"
                )
            
            answer = disease_name

            questions.append({
                'type': 5,
                'question': question,
                'answer': answer,
                'metabolite_id': metabolite_id,
                'metabolite_name': concentration['metabolite_name'],
                'disease_id': concentration['disease_id'],
                'disease_name': disease_name
            })
        return questions

    def generate_question_6(self, count: int) -> List[Dict]:
        """Type 6: Synonym + Additional Tests"""
        questions = []
        if not self.abnormal_concentrations:
            return questions
        
        candidates = self.abnormal_concentrations.copy()
        random.shuffle(candidates)
        
        for concentration in candidates:
            if len(questions) >= count: break
                
            metabolite_id = concentration['metabolite_id']
            metabolite_synonym = self.get_random_synonym(metabolite_id)
            disease_name = concentration['disease_name']
            biospecimen = concentration['biospecimen']
            
            other_metabolites = []
            for other_conc in self.abnormal_concentrations:
                if (other_conc['disease_id'] == concentration['disease_id'] and 
                    other_conc['metabolite_id'] != concentration['metabolite_id']):
                    other_metabolites.append(other_conc['metabolite_name'])
            
            unique_others = list(set(other_metabolites))
            
            if unique_others:
                question = f"Given abnormal {metabolite_synonym} concentration in {biospecimen}, what additional compounds should be tested when suspecting {disease_name}?"
                answer_str = ", ".join(unique_others)

                questions.append({
                    'type': 6,
                    'question': question,
                    'answer': answer_str,
                    'metabolite_id': metabolite_id,
                    'metabolite_name': concentration['metabolite_name'],
                    'disease_id': concentration['disease_id'],
                    'disease_name': disease_name
                })
        return questions

    def generate_question_7(self, count: int) -> List[Dict]:
        """Type 7: [Grouped and Deduplicated] Synonym + Normal/Abnormal Ranges"""
        questions = []
        metabolites = list(self.metabolite_concentration_mapping.keys())
        if not metabolites:
            return questions
        
        candidates = metabolites.copy()
        random.shuffle(candidates)
        
        for metabolite_id in candidates:
            if len(questions) >= count: break
                
            metabolite_name = self.raw_data.get(metabolite_id, {}).get('name', f'Metabolite_{metabolite_id}')
            metabolite_synonym = self.get_random_synonym(metabolite_id)
            concentrations = self.metabolite_concentration_mapping[metabolite_id]
            
            seen_conc_ids = set()
            abnormal_groups = defaultdict(set)
            normal_values = set()
            has_normal = False
            has_abnormal = False
            
            for conc in concentrations:
                c_id = conc['id']
                if c_id in seen_conc_ids:
                    continue
                seen_conc_ids.add(c_id)
                
                val = conc.get('concentration_value')
                unit = conc.get('concentration_units')
                bio = conc.get('biospecimen')
                c_type = conc.get('type')
                
                if not val or not unit:
                    continue
                
                value_key = f"{val} {unit} in {bio}"
                
                if c_type == 'normal':
                    normal_values.add(value_key)
                    has_normal = True
                elif c_type == 'abnormal':
                    dis_name = conc.get('disease_name', 'Unknown Condition')
                    abnormal_groups[value_key].add(dis_name)
                    has_abnormal = True
            
            if has_normal and has_abnormal:
                question = f"What are the normal and abnormal concentration ranges for {metabolite_synonym}?"
                
                normal_str = "Normal: " + "; ".join(sorted(list(normal_values)))
                
                abnormal_parts = []
                for val_key, diseases in abnormal_groups.items():
                    diseases_str = ", ".join(sorted(list(diseases)))
                    abnormal_parts.append(f"{val_key}")
                
                abnormal_str = "Abnormal: " + "; ".join(abnormal_parts)
                answer = f"{normal_str}\n{abnormal_str}"
                
                questions.append({
                    'type': 7,
                    'question': question,
                    'answer': answer,
                    'metabolite_id': metabolite_id,
                    'metabolite_name': metabolite_name,
                    'metabolite_synonym': metabolite_synonym
                })
        return questions # <--- Previously might have missed this line

    def generate_all_questions(self, counts: Dict[int, int]) -> List[Dict]:
        """Generate all types of questions"""
        all_questions = []
        
        question_generators = {
            1: self.generate_question_1,
            2: self.generate_question_2,
            3: self.generate_question_3,
            4: self.generate_question_4,
            5: self.generate_question_5,
            6: self.generate_question_6,
            7: self.generate_question_7,
        }
        
        for question_type, count in counts.items():
            if count > 0 and question_type in question_generators:
                print(f"Generating {count} questions of type {question_type}...")
                questions = question_generators[question_type](count)
                # This line was the error point; if questions is None, it would error
                if questions is None:
                    print(f"Error: Generator for type {question_type} returned None!")
                    questions = []
                all_questions.extend(questions)
        
        return all_questions
    
    def save_questions(self, questions: List[Dict], output_file: str):
        """Save questions to file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(questions, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(questions)} questions to {output_file}")

def main():
    """Main function"""
    generator = QuestionGenerator()
    
    if not os.path.exists(DATA_DIR):
        print(f"Warning: Data directory '{DATA_DIR}' does not exist.")
    
    generator.load_data()
    
    print("Generating questions...")
    questions = generator.generate_all_questions(QUESTION_COUNTS)
    
    generator.save_questions(questions, OUTPUT_FILE)
    
    type_counts = {}
    for q in questions:
        q_type = q['type']
        type_counts[q_type] = type_counts.get(q_type, 0) + 1
    
    print("\nQuestion generation completed!")
    print("Question type distribution:")
    for q_type, count in sorted(type_counts.items()):
        description = QUESTION_TYPE_DESCRIPTIONS.get(q_type, f"Type {q_type}")
        print(f"Type {q_type} ({description}): {count} questions")

if __name__ == "__main__":
    main()