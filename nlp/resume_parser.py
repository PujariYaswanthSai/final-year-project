"""
TalentSelect Pro: NLP Resume Parsing Module
Final Year Engineering Project

This module uses Natural Language Processing (spaCy) to extract
skills and relevant information from unstructured resume text.

Key Features:
- Text preprocessing and cleaning
- Named entity recognition
- Skill extraction
- Keyword matching
- Resume-to-job semantic matching
"""

import re
import spacy
from typing import Dict, List, Set, Tuple
from collections import Counter
import json


class ResumeParser:
    """
    NLP-based resume parser for extracting structured information
    from unstructured text data.
    
    Uses spaCy for linguistic analysis and custom skill extraction.
    """
    
    def __init__(self, config):
        """
        Initialize resume parser with spaCy model.
        
        Args:
            config: Configuration object with NLP parameters
        """
        self.config = config
        try:
            self.nlp = spacy.load(config.NLP_CONFIG['spacy_model'])
            print(f"SpaCy model '{config.NLP_CONFIG['spacy_model']}' loaded successfully.")
        except OSError:
            print("SpaCy model not found. Please install: python -m spacy download en_core_web_sm")
            raise
        
        # Common technical skills database
        self.skill_database = self._load_skill_database()
        
        # Programming languages
        self.programming_languages = {
            'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php',
            'swift', 'kotlin', 'go', 'rust', 'typescript', 'scala', 'r',
            'sql', 'html', 'css', 'bash', 'perl', 'matlab'
        }
        
        # Frameworks and tools
        self.frameworks_tools = {
            'react', 'angular', 'vue', 'django', 'flask', 'spring', 'node.js',
            'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy',
            'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'jenkins', 'git',
            'mongodb', 'postgresql', 'mysql', 'redis', 'elasticsearch'
        }
        
        # Soft skills
        self.soft_skills = {
            'leadership', 'communication', 'teamwork', 'problem solving',
            'critical thinking', 'time management', 'adaptability', 'creativity',
            'collaboration', 'project management', 'agile', 'scrum'
        }
    
    def _load_skill_database(self) -> Set[str]:
        """
        Load comprehensive skill database.
        
        Returns:
            set: Collection of known skills
        """
        # Comprehensive skill set for IT/Engineering
        skills = {
            # Programming
            'python', 'java', 'javascript', 'c++', 'c', 'c#', 'ruby', 'php',
            'swift', 'kotlin', 'go', 'rust', 'typescript', 'scala', 'r',
            
            # Web Technologies
            'html', 'css', 'react', 'angular', 'vue', 'node.js', 'express',
            'django', 'flask', 'spring boot', 'asp.net',
            
            # Data Science & ML
            'machine learning', 'deep learning', 'data science', 'nlp',
            'computer vision', 'tensorflow', 'pytorch', 'keras', 'scikit-learn',
            'pandas', 'numpy', 'matplotlib', 'seaborn',
            
            # Databases
            'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch',
            'oracle', 'sql server', 'cassandra',
            
            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'ci/cd',
            'terraform', 'ansible', 'linux', 'git', 'github', 'gitlab',
            
            # Methodologies
            'agile', 'scrum', 'kanban', 'waterfall', 'devops', 'tdd', 'bdd',
            
            # Soft Skills
            'leadership', 'communication', 'teamwork', 'problem solving',
            'analytical skills', 'project management'
        }
        
        return skills
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize resume text.
        
        Args:
            text (str): Raw resume text
            
        Returns:
            str: Cleaned text
        """
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\-\+\#\.]', ' ', text)
        
        # Normalize
        text = text.strip().lower()
        
        return text
    
    def extract_skills(self, text: str) -> List[str]:
        """
        Extract skills from resume text.
        
        Args:
            text (str): Resume text
            
        Returns:
            list: Extracted skills
        """
        text_clean = self.clean_text(text)
        doc = self.nlp(text_clean)
        
        extracted_skills = set()
        
        # Extract known skills
        for skill in self.skill_database:
            # Check for exact matches (word boundaries)
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_clean):
                extracted_skills.add(skill)
        
        # Extract from noun chunks (potential skills)
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.lower().strip()
            if (len(chunk_text) >= self.config.NLP_CONFIG['min_skill_length'] and
                chunk_text in self.skill_database):
                extracted_skills.add(chunk_text)
        
        # Limit number of skills
        max_skills = self.config.NLP_CONFIG['max_skills']
        return sorted(list(extracted_skills))[:max_skills]
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from resume.
        
        Args:
            text (str): Resume text
            
        Returns:
            dict: Extracted entities by type
        """
        doc = self.nlp(text)
        
        entities = {
            'PERSON': [],
            'ORG': [],  # Organizations/Companies
            'GPE': [],  # Locations
            'DATE': [],
            'PRODUCT': [],
            'MONEY': []
        }
        
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text)
        
        # Deduplicate
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def calculate_skill_match_score(self, resume_text: str, required_skills: List[str]) -> float:
        """
        Calculate skill match percentage between resume and job requirements.
        
        Args:
            resume_text (str): Resume text
            required_skills (list): List of required skills for job
            
        Returns:
            float: Match score (0-100)
        """
        extracted_skills = set(self.extract_skills(resume_text))
        required_skills_set = set([skill.lower() for skill in required_skills])
        
        if not required_skills_set:
            return 0.0
        
        matched_skills = extracted_skills.intersection(required_skills_set)
        match_score = (len(matched_skills) / len(required_skills_set)) * 100
        
        return round(match_score, 2)
    
    def categorize_skills(self, skills: List[str]) -> Dict[str, List[str]]:
        """
        Categorize extracted skills into technical and soft skills.
        
        Args:
            skills (list): List of extracted skills
            
        Returns:
            dict: Categorized skills
        """
        categorized = {
            'programming_languages': [],
            'frameworks_tools': [],
            'soft_skills': [],
            'other': []
        }
        
        for skill in skills:
            skill_lower = skill.lower()
            
            if skill_lower in self.programming_languages:
                categorized['programming_languages'].append(skill)
            elif skill_lower in self.frameworks_tools:
                categorized['frameworks_tools'].append(skill)
            elif skill_lower in self.soft_skills:
                categorized['soft_skills'].append(skill)
            else:
                categorized['other'].append(skill)
        
        return categorized
    
    def parse_resume(self, resume_text: str) -> Dict:
        """
        Complete resume parsing pipeline.
        
        Args:
            resume_text (str): Raw resume text
            
        Returns:
            dict: Parsed resume data
        """
        if not resume_text:
            return {
                'skills': [],
                'entities': {},
                'categorized_skills': {},
                'skill_count': 0,
                'error': 'Empty resume text'
            }
        
        try:
            # Clean text
            cleaned_text = self.clean_text(resume_text)
            
            # Extract skills
            skills = self.extract_skills(resume_text)
            
            # Extract entities
            entities = self.extract_entities(resume_text)
            
            # Categorize skills
            categorized_skills = self.categorize_skills(skills)
            
            return {
                'skills': skills,
                'skill_count': len(skills),
                'entities': entities,
                'categorized_skills': categorized_skills,
                'cleaned_text': cleaned_text[:500],  # First 500 chars
                'success': True
            }
        
        except Exception as e:
            return {
                'skills': [],
                'entities': {},
                'categorized_skills': {},
                'skill_count': 0,
                'error': str(e),
                'success': False
            }
    
    def generate_skill_features(self, resume_text: str) -> Dict[str, float]:
        """
        Generate numerical features from resume for ML model.
        
        Args:
            resume_text (str): Resume text
            
        Returns:
            dict: Numerical features
        """
        parsed = self.parse_resume(resume_text)
        
        features = {
            'total_skills': parsed['skill_count'],
            'programming_skills': len(parsed['categorized_skills'].get('programming_languages', [])),
            'framework_skills': len(parsed['categorized_skills'].get('frameworks_tools', [])),
            'soft_skills': len(parsed['categorized_skills'].get('soft_skills', [])),
            'companies_mentioned': len(parsed['entities'].get('ORG', [])),
            'text_length': len(parsed.get('cleaned_text', '')),
        }
        
        return features


class SkillMatcher:
    """
    Advanced skill matching for job-candidate alignment.
    """
    
    def __init__(self, parser: ResumeParser):
        """
        Initialize skill matcher.
        
        Args:
            parser (ResumeParser): Resume parser instance
        """
        self.parser = parser
    
    def match_candidate_to_job(
        self, 
        resume_text: str, 
        job_requirements: Dict
    ) -> Dict:
        """
        Match candidate resume to job requirements.
        
        Args:
            resume_text (str): Candidate resume
            job_requirements (dict): Job requirements with required skills
            
        Returns:
            dict: Matching analysis
        """
        parsed_resume = self.parser.parse_resume(resume_text)
        required_skills = job_requirements.get('required_skills', [])
        
        candidate_skills = set([s.lower() for s in parsed_resume['skills']])
        required_skills_set = set([s.lower() for s in required_skills])
        
        matched_skills = candidate_skills.intersection(required_skills_set)
        missing_skills = required_skills_set - candidate_skills
        
        match_percentage = (
            len(matched_skills) / len(required_skills_set) * 100 
            if required_skills_set else 0
        )
        
        return {
            'match_percentage': round(match_percentage, 2),
            'matched_skills': list(matched_skills),
            'missing_skills': list(missing_skills),
            'total_candidate_skills': len(candidate_skills),
            'total_required_skills': len(required_skills_set),
            'recommendation': self._generate_recommendation(match_percentage)
        }
    
    def _generate_recommendation(self, match_percentage: float) -> str:
        """
        Generate hiring recommendation based on match percentage.
        
        Args:
            match_percentage (float): Skill match percentage
            
        Returns:
            str: Recommendation
        """
        if match_percentage >= 80:
            return "Strong Match - Highly Recommended"
        elif match_percentage >= 60:
            return "Good Match - Recommended for Interview"
        elif match_percentage >= 40:
            return "Moderate Match - Consider with Additional Assessment"
        else:
            return "Weak Match - Not Recommended"
