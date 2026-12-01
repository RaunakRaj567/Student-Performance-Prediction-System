"""
Model service for loading Student Performance prediction models and handling data transformations,
mode imputations, and inference across all 4 targets.
"""

import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

# Ordinal mappings from notebook cell 33
ORDINAL_MAPPINGS = {
    'education_level': {'High School': 0, 'Undergraduate': 1},
    'family_income': {'Low': 0, 'Lower-Middle': 1, 'Middle': 2, 'Upper-Middle': 3, 'High': 4},
    'parent_education': {'High School': 0, 'Associate': 1, 'Bachelor': 2, 'Master': 3, 'Doctorate': 4},
    'class_participation': {'Low': 0, 'Medium': 1, 'High': 2},
    'study_consistency': {'Low': 0, 'Medium': 1, 'High': 2},
    'study_environment': {'Noisy': 0, 'Moderate': 1, 'Quiet': 2},
    'revision_frequency': {'Rarely': 0, 'Weekly': 1, 'Daily': 2},
    'notes_quality': {'Poor': 0, 'Average': 1, 'Excellent': 2},
    'sleep_quality': {'Poor': 0, 'Fair': 1, 'Good': 2, 'Excellent': 3},
    'break_frequency': {'Rarely': 0, 'Occasionally': 1, 'Frequently': 2},
    'motivation_level': {'Low': 0, 'Medium': 1, 'High': 2},
    'device_availability': {'Shared': 0, 'Dedicated': 1},
    'educational_app_usage': {'Low': 0, 'Moderate': 1, 'High': 2},
    'exam_difficulty': {'Easy': 0, 'Medium': 1, 'Hard': 2}
}

BINARY_MAPPINGS = {
    'private_tuition': {'No': 0, 'Yes': 1, 0: 0, 1: 1, '0': 0, '1': 1},
    'internet_access': {'No': 0, 'Yes': 1, 0: 0, 1: 1, '0': 0, '1': 1}
}

TARGET_MAPPINGS = {
    'pass_status': {0: 'Fail', 1: 'Pass'},
    'performance_level': {0: 'Low', 1: 'Medium', 2: 'High'},
    'performance_grade': {0: 'F', 1: 'D', 2: 'C', 3: 'B', 4: 'A'}
}

# 45 Features in exact model training order
FEATURE_ORDER = [
    'age', 'education_level', 'family_income', 'parent_education',
    'previous_exam_score', 'previous_gpa', 'attendance_percentage',
    'assignment_completion_rate', 'class_participation', 'study_hours_per_day',
    'self_study_hours', 'private_tuition', 'online_learning_hours',
    'study_consistency', 'study_environment', 'revision_frequency',
    'practice_tests_completed', 'notes_quality', 'sleep_hours',
    'sleep_quality', 'daily_screen_time', 'physical_activity_hours',
    'break_frequency', 'stress_level', 'motivation_level',
    'internet_access', 'device_availability', 'educational_app_usage',
    'online_course_hours', 'exam_difficulty', 'exam_preparation_days',
    'questions_attempted', 'questions_correct', 'time_management_score',
    'exam_anxiety_level', 'gender_Male', 'gender_Other',
    'school_type_Private', 'school_type_Public',
    'study_method_Group Study', 'study_method_Practice Tests',
    'study_method_Self-Reading', 'study_method_Summarizing',
    'urban_rural_Suburban', 'urban_rural_Urban'
]

# Mode values from cleaned dataset (for 45 model features)
CLEAN_MODES = {
    "age": 17,
    "education_level": 0,
    "family_income": 2,
    "parent_education": 0,
    "previous_exam_score": 100.0,
    "previous_gpa": 2.78,
    "attendance_percentage": 84.75,
    "assignment_completion_rate": 100.0,
    "class_participation": 1,
    "study_hours_per_day": 0.5,
    "self_study_hours": 1.2,
    "private_tuition": 0,
    "online_learning_hours": 0.06,
    "study_consistency": 1,
    "study_environment": 2,
    "revision_frequency": 1,
    "practice_tests_completed": 5,
    "notes_quality": 1,
    "sleep_hours": 7.17,
    "sleep_quality": 1,
    "daily_screen_time": 1.0,
    "physical_activity_hours": 12.0,
    "break_frequency": 1,
    "stress_level": 10,
    "motivation_level": 1,
    "internet_access": 1,
    "device_availability": 1,
    "educational_app_usage": 1,
    "online_course_hours": 0.02,
    "exam_difficulty": 1,
    "exam_preparation_days": 9,
    "questions_attempted": 87,
    "questions_correct": 56,
    "time_management_score": 79.0,
    "exam_anxiety_level": 10.0,
    "gender_Male": 0,
    "gender_Other": 0,
    "school_type_Private": 0,
    "school_type_Public": 1,
    "study_method_Group Study": 0,
    "study_method_Practice Tests": 0,
    "study_method_Self-Reading": 0,
    "study_method_Summarizing": 0,
    "urban_rural_Suburban": 0,
    "urban_rural_Urban": 0
}

# Raw column modes for 39 intuitive user fields
RAW_MODES = {
    "age": 17,
    "gender": "Male",
    "education_level": "High School",
    "school_type": "Public",
    "family_income": "Middle",
    "parent_education": "High School",
    "urban_rural": "Urban",
    "previous_exam_score": 100.0,
    "previous_gpa": 2.78,
    "attendance_percentage": 100.0,
    "assignment_completion_rate": 100.0,
    "class_participation": "Medium",
    "study_hours_per_day": 0.5,
    "self_study_hours": 1.2,
    "private_tuition": "No",
    "online_learning_hours": 0.06,
    "study_consistency": "Medium",
    "study_environment": "Quiet",
    "study_method": "Flashcards",
    "revision_frequency": "Weekly",
    "practice_tests_completed": 5,
    "notes_quality": "Average",
    "sleep_hours": 7.17,
    "sleep_quality": "Fair",
    "daily_screen_time": 1.0,
    "physical_activity_hours": 12.0,
    "break_frequency": "Occasionally",
    "stress_level": 10,
    "motivation_level": "Medium",
    "internet_access": "Yes",
    "device_availability": "Dedicated",
    "educational_app_usage": "Moderate",
    "online_course_hours": 0.02,
    "exam_difficulty": "Medium",
    "exam_preparation_days": 9,
    "questions_attempted": 87,
    "questions_correct": 56,
    "time_management_score": 79.0,
    "exam_anxiety_level": 10.0
}

# UI Field definitions with metadata
UI_FIELDS = [
    # Category: academic
    {
        "id": "previous_exam_score",
        "label": "Previous Exam Score",
        "category": "academic",
        "type": "number",
        "min": 0.0,
        "max": 100.0,
        "step": 0.1,
        "unit": "/100",
        "mode_value": 100.0,
        "description": "Student's score in the previous examination"
    },
    {
        "id": "previous_gpa",
        "label": "Previous GPA",
        "category": "academic",
        "type": "number",
        "min": 0.0,
        "max": 4.0,
        "step": 0.01,
        "unit": "/4.0",
        "mode_value": 2.78,
        "description": "Cumulative GPA before the current semester"
    },
    {
        "id": "attendance_percentage",
        "label": "Attendance Rate",
        "category": "academic",
        "type": "number",
        "min": 0.0,
        "max": 100.0,
        "step": 0.1,
        "unit": "%",
        "mode_value": 100.0,
        "description": "Classroom attendance record percentage"
    },
    {
        "id": "assignment_completion_rate",
        "label": "Assignment Completion",
        "category": "academic",
        "type": "number",
        "min": 0.0,
        "max": 100.0,
        "step": 0.1,
        "unit": "%",
        "mode_value": 100.0,
        "description": "Percentage of homework and coursework submitted"
    },
    {
        "id": "practice_tests_completed",
        "label": "Practice Tests Done",
        "category": "academic",
        "type": "number",
        "min": 0,
        "max": 50,
        "step": 1,
        "unit": "tests",
        "mode_value": 5,
        "description": "Number of mock and practice tests taken"
    },
    {
        "id": "class_participation",
        "label": "Class Participation",
        "category": "academic",
        "type": "select",
        "options": ["Low", "Medium", "High"],
        "mode_value": "Medium",
        "description": "Active engagement in classroom discussions"
    },
    {
        "id": "notes_quality",
        "label": "Notes Quality",
        "category": "academic",
        "type": "select",
        "options": ["Poor", "Average", "Excellent"],
        "mode_value": "Average",
        "description": "Thoroughness and organization of class notes"
    },

    # Category: study
    {
        "id": "study_hours_per_day",
        "label": "Study Hours / Day",
        "category": "study",
        "type": "number",
        "min": 0.0,
        "max": 24.0,
        "step": 0.25,
        "unit": "hrs",
        "mode_value": 0.5,
        "description": "Total daily hours spent studying"
    },
    {
        "id": "self_study_hours",
        "label": "Self-Study Hours",
        "category": "study",
        "type": "number",
        "min": 0.0,
        "max": 24.0,
        "step": 0.25,
        "unit": "hrs",
        "mode_value": 1.2,
        "description": "Hours spent on independent self-study without tutors"
    },
    {
        "id": "study_consistency",
        "label": "Study Consistency",
        "category": "study",
        "type": "select",
        "options": ["Low", "Medium", "High"],
        "mode_value": "Medium",
        "description": "Regularity of daily study routines"
    },
    {
        "id": "study_environment",
        "label": "Study Environment",
        "category": "study",
        "type": "select",
        "options": ["Noisy", "Moderate", "Quiet"],
        "mode_value": "Quiet",
        "description": "Noise and distraction level of study space"
    },
    {
        "id": "study_method",
        "label": "Primary Study Method",
        "category": "study",
        "type": "select",
        "options": ["Flashcards", "Group Study", "Practice Tests", "Self-Reading", "Summarizing"],
        "mode_value": "Flashcards",
        "description": "Dominant learning technique used"
    },
    {
        "id": "revision_frequency",
        "label": "Revision Frequency",
        "category": "study",
        "type": "select",
        "options": ["Rarely", "Weekly", "Daily"],
        "mode_value": "Weekly",
        "description": "How often previous topics are reviewed"
    },
    {
        "id": "private_tuition",
        "label": "Private Tuition",
        "category": "study",
        "type": "select",
        "options": ["No", "Yes"],
        "mode_value": "No",
        "description": "Whether the student receives external private tutoring"
    },
    {
        "id": "online_learning_hours",
        "label": "Online Learning Hours",
        "category": "study",
        "type": "number",
        "min": 0.0,
        "max": 24.0,
        "step": 0.1,
        "unit": "hrs",
        "mode_value": 0.06,
        "description": "Daily hours spent learning through online resources"
    },
    {
        "id": "online_course_hours",
        "label": "Online Course Hours",
        "category": "study",
        "type": "number",
        "min": 0.0,
        "max": 24.0,
        "step": 0.1,
        "unit": "hrs",
        "mode_value": 0.02,
        "description": "Hours spent attending structured online courses"
    },
    {
        "id": "educational_app_usage",
        "label": "Ed-App Usage",
        "category": "study",
        "type": "select",
        "options": ["Low", "Moderate", "High"],
        "mode_value": "Moderate",
        "description": "Utilization level of educational mobile/web apps"
    },

    # Category: lifestyle
    {
        "id": "sleep_hours",
        "label": "Sleep Hours / Night",
        "category": "lifestyle",
        "type": "number",
        "min": 0.0,
        "max": 16.0,
        "step": 0.25,
        "unit": "hrs",
        "mode_value": 7.17,
        "description": "Average nocturnal sleep duration"
    },
    {
        "id": "sleep_quality",
        "label": "Sleep Quality",
        "category": "lifestyle",
        "type": "select",
        "options": ["Poor", "Fair", "Good", "Excellent"],
        "mode_value": "Fair",
        "description": "Perceived restfulness and sleep depth"
    },
    {
        "id": "daily_screen_time",
        "label": "Daily Screen Time",
        "category": "lifestyle",
        "type": "number",
        "min": 0.0,
        "max": 24.0,
        "step": 0.25,
        "unit": "hrs",
        "mode_value": 1.0,
        "description": "Non-academic leisure screen time per day"
    },
    {
        "id": "physical_activity_hours",
        "label": "Physical Activity",
        "category": "lifestyle",
        "type": "number",
        "min": 0.0,
        "max": 24.0,
        "step": 0.5,
        "unit": "hrs/wk",
        "mode_value": 12.0,
        "description": "Hours of exercise, sports, or physical workout"
    },
    {
        "id": "break_frequency",
        "label": "Break Frequency",
        "category": "lifestyle",
        "type": "select",
        "options": ["Rarely", "Occasionally", "Frequently"],
        "mode_value": "Occasionally",
        "description": "Frequency of short rest breaks during study sessions"
    },
    {
        "id": "stress_level",
        "label": "Stress Level (1-10)",
        "category": "lifestyle",
        "type": "number",
        "min": 1,
        "max": 10,
        "step": 1,
        "unit": "scale",
        "mode_value": 10,
        "description": "Self-reported overall emotional/academic stress level"
    },
    {
        "id": "motivation_level",
        "label": "Motivation Level",
        "category": "lifestyle",
        "type": "select",
        "options": ["Low", "Medium", "High"],
        "mode_value": "Medium",
        "description": "Drive and enthusiasm towards academic achievement"
    },
    {
        "id": "exam_anxiety_level",
        "label": "Exam Anxiety Level",
        "category": "lifestyle",
        "type": "number",
        "min": 1.0,
        "max": 10.0,
        "step": 0.1,
        "unit": "/10",
        "mode_value": 10.0,
        "description": "Nervousness experienced during test situations"
    },

    # Category: exam
    {
        "id": "questions_attempted",
        "label": "Questions Attempted",
        "category": "exam",
        "type": "number",
        "min": 0,
        "max": 100,
        "step": 1,
        "unit": "items",
        "mode_value": 87,
        "description": "Total number of exam questions tackled"
    },
    {
        "id": "questions_correct",
        "label": "Questions Correct",
        "category": "exam",
        "type": "number",
        "min": 0,
        "max": 100,
        "step": 1,
        "unit": "items",
        "mode_value": 56,
        "description": "Number of questions answered accurately"
    },
    {
        "id": "exam_difficulty",
        "label": "Exam Difficulty",
        "category": "exam",
        "type": "select",
        "options": ["Easy", "Medium", "Hard"],
        "mode_value": "Medium",
        "description": "Overall complexity level of the exam paper"
    },
    {
        "id": "exam_preparation_days",
        "label": "Prep Duration",
        "category": "exam",
        "type": "number",
        "min": 1,
        "max": 180,
        "step": 1,
        "unit": "days",
        "mode_value": 9,
        "description": "Consecutive days spent preparing specifically for this exam"
    },
    {
        "id": "time_management_score",
        "label": "Time Management",
        "category": "exam",
        "type": "number",
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "unit": "/100",
        "mode_value": 79.0,
        "description": "Efficiency rating in allocating test time across sections"
    },

    # Category: demographics
    {
        "id": "age",
        "label": "Age",
        "category": "demographics",
        "type": "number",
        "min": 12,
        "max": 30,
        "step": 1,
        "unit": "yrs",
        "mode_value": 17,
        "description": "Student's age in years"
    },
    {
        "id": "gender",
        "label": "Gender",
        "category": "demographics",
        "type": "select",
        "options": ["Female", "Male", "Other"],
        "mode_value": "Male",
        "description": "Gender identification"
    },
    {
        "id": "education_level",
        "label": "Education Level",
        "category": "demographics",
        "type": "select",
        "options": ["High School", "Undergraduate"],
        "mode_value": "High School",
        "description": "Current educational enrollment stage"
    },
    {
        "id": "school_type",
        "label": "School Type",
        "category": "demographics",
        "type": "select",
        "options": ["Public", "Private", "Charter"],
        "mode_value": "Public",
        "description": "Institutional governance of the school"
    },
    {
        "id": "family_income",
        "label": "Family Income Level",
        "category": "demographics",
        "type": "select",
        "options": ["Low", "Lower-Middle", "Middle", "Upper-Middle", "High"],
        "mode_value": "Middle",
        "description": "Household income bracket"
    },
    {
        "id": "parent_education",
        "label": "Parent Education",
        "category": "demographics",
        "type": "select",
        "options": ["High School", "Associate", "Bachelor", "Master", "Doctorate"],
        "mode_value": "High School",
        "description": "Highest educational qualification of parents"
    },
    {
        "id": "urban_rural",
        "label": "Residential Area",
        "category": "demographics",
        "type": "select",
        "options": ["Urban", "Suburban", "Rural"],
        "mode_value": "Urban",
        "description": "Location setting of the student's residence"
    },
    {
        "id": "internet_access",
        "label": "Internet Access",
        "category": "demographics",
        "type": "select",
        "options": ["No", "Yes"],
        "mode_value": "Yes",
        "description": "Reliable high-speed internet availability at home"
    },
    {
        "id": "device_availability",
        "label": "Device Availability",
        "category": "demographics",
        "type": "select",
        "options": ["Shared", "Dedicated"],
        "mode_value": "Dedicated",
        "description": "Personal computer/tablet or shared family device"
    }
]

# Realistic student samples for testing
SAMPLE_STUDENTS = {
    "high": {
        "title": "High Achiever (Actual Grade A)",
        "age": 20,
        "gender": "Female",
        "education_level": "High School",
        "school_type": "Public",
        "family_income": "Middle",
        "parent_education": "High School",
        "urban_rural": "Rural",
        "previous_exam_score": 78.36,
        "previous_gpa": 2.95,
        "attendance_percentage": 81.49,
        "assignment_completion_rate": 65.18,
        "class_participation": "Medium",
        "study_hours_per_day": 4.94,
        "self_study_hours": 2.63,
        "private_tuition": "No",
        "online_learning_hours": 1.75,
        "study_consistency": "Medium",
        "study_environment": "Moderate",
        "study_method": "Flashcards",
        "revision_frequency": "Rarely",
        "practice_tests_completed": 8,
        "notes_quality": "Average",
        "sleep_hours": 6.31,
        "sleep_quality": "Excellent",
        "daily_screen_time": 3.8,
        "physical_activity_hours": 0.93,
        "break_frequency": "Frequently",
        "stress_level": 10,
        "motivation_level": "High",
        "internet_access": "Yes",
        "device_availability": "Shared",
        "educational_app_usage": "Low",
        "online_course_hours": 2.15,
        "exam_difficulty": "Medium",
        "exam_preparation_days": 27,
        "questions_attempted": 95,
        "questions_correct": 86,
        "time_management_score": 79.0,
        "exam_anxiety_level": 9.39
    },
    "medium": {
        "title": "Average Student (Actual Grade C)",
        "age": 18,
        "gender": "Male",
        "education_level": "High School",
        "school_type": "Public",
        "family_income": "High",
        "parent_education": "High School",
        "urban_rural": "Rural",
        "previous_exam_score": 67.68,
        "previous_gpa": 2.78,
        "attendance_percentage": 97.11,
        "assignment_completion_rate": 65.46,
        "class_participation": "Medium",
        "study_hours_per_day": 3.18,
        "self_study_hours": 1.67,
        "private_tuition": "Yes",
        "online_learning_hours": 1.02,
        "study_consistency": "Medium",
        "study_environment": "Quiet",
        "study_method": "Self-Reading",
        "revision_frequency": "Daily",
        "practice_tests_completed": 6,
        "notes_quality": "Average",
        "sleep_hours": 8.83,
        "sleep_quality": "Fair",
        "daily_screen_time": 8.37,
        "physical_activity_hours": 1.64,
        "break_frequency": "Occasionally",
        "stress_level": 6,
        "motivation_level": "Medium",
        "internet_access": "Yes",
        "device_availability": "Shared",
        "educational_app_usage": "Moderate",
        "online_course_hours": 1.08,
        "exam_difficulty": "Hard",
        "exam_preparation_days": 27,
        "questions_attempted": 96,
        "questions_correct": 65,
        "time_management_score": 55.27,
        "exam_anxiety_level": 6.12
    },
    "low": {
        "title": "At-Risk Student (Actual Grade F)",
        "age": 15,
        "gender": "Male",
        "education_level": "Undergraduate",
        "school_type": "Public",
        "family_income": "Lower-Middle",
        "parent_education": "Associate",
        "urban_rural": "Suburban",
        "previous_exam_score": 61.28,
        "previous_gpa": 2.43,
        "attendance_percentage": 86.47,
        "assignment_completion_rate": 70.12,
        "class_participation": "High",
        "study_hours_per_day": 2.42,
        "self_study_hours": 1.65,
        "private_tuition": "Yes",
        "online_learning_hours": 6.23,
        "study_consistency": "High",
        "study_environment": "Noisy",
        "study_method": "Practice Tests",
        "revision_frequency": "Weekly",
        "practice_tests_completed": 7,
        "notes_quality": "Excellent",
        "sleep_hours": 6.55,
        "sleep_quality": "Good",
        "daily_screen_time": 5.99,
        "physical_activity_hours": 1.51,
        "break_frequency": "Occasionally",
        "stress_level": 10,
        "motivation_level": "Medium",
        "internet_access": "Yes",
        "device_availability": "Dedicated",
        "educational_app_usage": "Low",
        "online_course_hours": 2.01,
        "exam_difficulty": "Hard",
        "exam_preparation_days": 14,
        "questions_attempted": 94,
        "questions_correct": 35,
        "time_management_score": 70.21,
        "exam_anxiety_level": 8.34
    }
}

class ModelService:
    def __init__(self):
        self.models_loaded = False
        self.linear_exam_score = None
        self.logistic_pass_status = None
        self.logistic_performance_grade = None
        self.logistic_performance_level = None
        self.load_models()

    def load_models(self):
        """Loads the 4 pre-trained pickle models."""
        try:
            with open("linear_exam_score.pkl", "rb") as f:
                self.linear_exam_score = pickle.load(f)
            with open("logistic_pass_status.pkl", "rb") as f:
                self.logistic_pass_status = pickle.load(f)
            with open("logistic_performance_grade.pkl", "rb") as f:
                self.logistic_performance_grade = pickle.load(f)
            with open("logistic_performance_level.pkl", "rb") as f:
                self.logistic_performance_level = pickle.load(f)
            self.models_loaded = True
            print("Successfully loaded all 4 models.")
        except Exception as e:
            print(f"Error loading models: {e}")
            self.models_loaded = False

    def transform_and_impute(self, user_inputs: Dict[str, Any]) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Takes user input dictionary (may contain intuitive field names or encoded column names).
        If ANY input box is left empty, None, or omitted, automatically places the mode value from that column!
        Returns:
            - DataFrame with 1 row matching FEATURE_ORDER
            - List of imputed fields with their mode values
            - Complete resolved input dictionary
        """
        resolved_inputs = {}
        imputed_fields = []

        # Step 1: Resolve all 39 intuitive fields with auto-mode placement
        for field in UI_FIELDS:
            fid = field["id"]
            mode_val = RAW_MODES[fid]
            val = user_inputs.get(fid)

            # Check if user left this input box empty or omitted
            if val is None or val == "" or (isinstance(val, str) and val.strip() == ""):
                resolved_inputs[fid] = mode_val
                imputed_fields.append({
                    "field": fid,
                    "label": field["label"],
                    "mode_value": mode_val,
                    "reason": "Input left empty -> automatically placed column mode"
                })
            else:
                # Value provided by user; cast to appropriate type
                if field["type"] == "number":
                    try:
                        resolved_inputs[fid] = float(val) if "." in str(val) else int(float(val))
                    except (ValueError, TypeError):
                        resolved_inputs[fid] = mode_val
                        imputed_fields.append({
                            "field": fid,
                            "label": field["label"],
                            "mode_value": mode_val,
                            "reason": "Invalid numerical input -> replaced with column mode"
                        })
                else:
                    resolved_inputs[fid] = str(val)

        # Step 2: Encode resolved inputs into the exact 45 model features
        feature_dict = {}

        # 2a: Direct numerical features
        numeric_fields = [
            'age', 'previous_exam_score', 'previous_gpa', 'attendance_percentage',
            'assignment_completion_rate', 'study_hours_per_day', 'self_study_hours',
            'online_learning_hours', 'practice_tests_completed', 'sleep_hours',
            'daily_screen_time', 'physical_activity_hours', 'stress_level',
            'online_course_hours', 'exam_preparation_days', 'questions_attempted',
            'questions_correct', 'time_management_score', 'exam_anxiety_level'
        ]
        for col in numeric_fields:
            feature_dict[col] = float(resolved_inputs[col])

        # 2b: Ordinal mapped features
        for col, mapping in ORDINAL_MAPPINGS.items():
            val = resolved_inputs[col]
            if val in mapping:
                feature_dict[col] = mapping[val]
            elif isinstance(val, (int, float)) and int(val) in mapping.values():
                feature_dict[col] = int(val)
            else:
                feature_dict[col] = CLEAN_MODES[col]

        # 2c: Binary mapped features
        for col, mapping in BINARY_MAPPINGS.items():
            val = resolved_inputs[col]
            if val in mapping:
                feature_dict[col] = mapping[val]
            else:
                feature_dict[col] = CLEAN_MODES[col]

        # 2d: Nominal one-hot encoded features
        # Gender: 'Female' is dropped baseline
        gender = str(resolved_inputs['gender']).strip()
        feature_dict['gender_Male'] = 1 if gender.lower() == 'male' else 0
        feature_dict['gender_Other'] = 1 if gender.lower() == 'other' else 0

        # School Type: 'Charter' is dropped baseline
        school = str(resolved_inputs['school_type']).strip()
        feature_dict['school_type_Private'] = 1 if school.lower() == 'private' else 0
        feature_dict['school_type_Public'] = 1 if school.lower() == 'public' else 0

        # Study Method: 'Flashcards' is dropped baseline
        method = str(resolved_inputs['study_method']).strip()
        feature_dict['study_method_Group Study'] = 1 if method.lower() == 'group study' else 0
        feature_dict['study_method_Practice Tests'] = 1 if method.lower() == 'practice tests' else 0
        feature_dict['study_method_Self-Reading'] = 1 if method.lower() == 'self-reading' else 0
        feature_dict['study_method_Summarizing'] = 1 if method.lower() == 'summarizing' else 0

        # Urban/Rural: 'Rural' is dropped baseline
        area = str(resolved_inputs['urban_rural']).strip()
        feature_dict['urban_rural_Suburban'] = 1 if area.lower() == 'suburban' else 0
        feature_dict['urban_rural_Urban'] = 1 if area.lower() == 'urban' else 0

        # Direct 45-feature overrides if provided in user_inputs
        for f in FEATURE_ORDER:
            if f in user_inputs and user_inputs[f] not in [None, ""]:
                try:
                    feature_dict[f] = float(user_inputs[f])
                except (ValueError, TypeError):
                    pass

        # Build single-row DataFrame in exact order
        df_row = pd.DataFrame([[feature_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)
        return df_row, imputed_fields, resolved_inputs

    def predict(self, user_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Runs prediction on user inputs across all 4 targets."""
        if not self.models_loaded:
            self.load_models()
            if not self.models_loaded:
                raise RuntimeError("Prediction models could not be loaded.")

        df_input, imputed_fields, resolved_inputs = self.transform_and_impute(user_inputs)

        # 1. Exam Score (Linear Regression)
        raw_score = float(self.linear_exam_score.predict(df_input)[0])
        exam_score = round(max(0.0, min(100.0, raw_score)), 2)

        # 2. Pass Status (Logistic Regression)
        pass_pred = int(self.logistic_pass_status.predict(df_input)[0])
        pass_prob = self.logistic_pass_status.predict_proba(df_input)[0]
        pass_label = TARGET_MAPPINGS['pass_status'].get(pass_pred, "Unknown")
        pass_confidence = round(float(pass_prob[pass_pred]) * 100, 2)

        # 3. Performance Grade (Logistic Regression: F, D, C, B, A)
        grade_pred = int(self.logistic_performance_grade.predict(df_input)[0])
        grade_prob = self.logistic_performance_grade.predict_proba(df_input)[0]
        grade_label = TARGET_MAPPINGS['performance_grade'].get(grade_pred, "Unknown")
        grade_prob_dict = {
            TARGET_MAPPINGS['performance_grade'][i]: round(float(grade_prob[i]) * 100, 2)
            for i in range(len(grade_prob))
        }

        # 4. Performance Level (Logistic Regression: Low, Medium, High)
        level_pred = int(self.logistic_performance_level.predict(df_input)[0])
        level_prob = self.logistic_performance_level.predict_proba(df_input)[0]
        level_label = TARGET_MAPPINGS['performance_level'].get(level_pred, "Unknown")
        level_prob_dict = {
            TARGET_MAPPINGS['performance_level'][i]: round(float(level_prob[i]) * 100, 2)
            for i in range(len(level_prob))
        }

        return {
            "predictions": {
                "exam_score": exam_score,
                "pass_status": {
                    "code": pass_pred,
                    "label": pass_label,
                    "confidence_pct": pass_confidence,
                    "probability_fail": round(float(pass_prob[0]) * 100, 2),
                    "probability_pass": round(float(pass_prob[1]) * 100, 2)
                },
                "performance_grade": {
                    "code": grade_pred,
                    "label": grade_label,
                    "confidence_pct": round(float(grade_prob[grade_pred]) * 100, 2),
                    "probabilities": grade_prob_dict
                },
                "performance_level": {
                    "code": level_pred,
                    "label": level_label,
                    "confidence_pct": round(float(level_prob[level_pred]) * 100, 2),
                    "probabilities": level_prob_dict
                }
            },
            "imputed_fields": imputed_fields,
            "total_imputed_count": len(imputed_fields),
            "total_fields_count": len(UI_FIELDS),
            "auto_mode_active": True,
            "inputs_used": resolved_inputs
        }

# Global instance
model_service = ModelService()
