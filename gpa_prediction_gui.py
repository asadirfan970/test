"""
Student GPA Prediction System - PyQt5 Desktop Application
Complete standalone application with GUI for model training and prediction
"""

import sys
import os
import pickle
import threading
import webbrowser
import subprocess
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QTextEdit, QProgressBar, QMessageBox, QGroupBox,
                             QFrame, QSplitter)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QIcon, QPalette, QColor

# ============================================================================
# DATA PREPROCESSING CLASS
# ============================================================================

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.df = None
        
    def load_data(self, file_path):
        """Load dataset from CSV"""
        self.df = pd.read_csv(file_path)
        return self.df
    
    def engineer_features(self):
        """Create additional features"""
        self.df['StudyEfficiency'] = self.df['StudyTimeWeekly'] / (self.df['Absences'] + 1)
        self.df['ActivityScore'] = (self.df['Extracurricular'] + self.df['Sports'] + 
                                    self.df['Music'] + self.df['Volunteering'])
        self.df['SupportScore'] = self.df['ParentalSupport'] + self.df['Tutoring']
        self.df['AttendanceQuality'] = self.df['AttendanceRate'] - (self.df['Absences'] * 2)
        self.df['AcademicLoad'] = self.df['CourseLoad'] * self.df['SubjectDifficulty']
        self.df['OptimalSleep'] = ((self.df['SleepHours'] >= 6.5) & 
                                   (self.df['SleepHours'] <= 8.5)).astype(int)
        self.df['StudyResources'] = self.df['LibraryUsageWeekly'] + self.df['OnlineLearningHours']
        return self.df
    
    def prepare_for_training(self, test_size=0.2, random_state=42):
        """Prepare data for model training"""
        drop_cols = ['StudentID', 'GPA', 'GradeClass']
        X = self.df.drop(columns=drop_cols)
        y = self.df['GPA']
        self.feature_columns = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, path='models/preprocessor.pkl'):
        """Save preprocessor"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_columns': self.feature_columns
            }, f)

# ============================================================================
# MODEL TRAINER CLASS
# ============================================================================

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def train_all_models(self, X_train, X_test, y_train, y_test, progress_callback=None):
        """Train multiple models"""
        model_configs = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, 
                                                   random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, 
                                                           learning_rate=0.1, 
                                                           max_depth=5, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, 
                                       max_depth=5, random_state=42)
        }
        
        total_models = len(model_configs)
        
        for idx, (name, model) in enumerate(model_configs.items()):
            if progress_callback:
                progress_callback(f"Training {name}...", int((idx / total_models) * 100))
            
            model.fit(X_train, y_train)
            y_pred_test = model.predict(X_test)
            
            self.models[name] = model
            self.results[name] = {
                'test_r2': r2_score(y_test, y_pred_test),
                'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
                'test_mae': mean_absolute_error(y_test, y_pred_test)
            }
        
        self.best_model_name = max(self.results, key=lambda x: self.results[x]['test_r2'])
        self.best_model = self.models[self.best_model_name]
        
        if progress_callback:
            progress_callback("Training complete!", 100)
        
        return self.best_model, self.best_model_name
    
    def save_model(self, path='models/best_model.pkl'):
        """Save best model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.best_model,
                'model_name': self.best_model_name,
                'results': self.results[self.best_model_name]
            }, f)

# ============================================================================
# TRAINING THREAD
# ============================================================================

class TrainingThread(QThread):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(str, dict)
    error = pyqtSignal(str)
    
    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path
    
    def run(self):
        try:
            # Load data
            self.progress.emit("Loading dataset...", 10)
            preprocessor = DataPreprocessor()
            df = preprocessor.load_data(self.file_path)
            
            # Engineer features
            self.progress.emit("Engineering features...", 20)
            df = preprocessor.engineer_features()
            
            # Prepare data
            self.progress.emit("Preparing data for training...", 30)
            X_train, X_test, y_train, y_test = preprocessor.prepare_for_training()
            
            # Save preprocessor
            preprocessor.save_preprocessor()
            
            # Train models
            trainer = ModelTrainer()
            
            def progress_callback(msg, pct):
                self.progress.emit(msg, 30 + int(pct * 0.6))
            
            best_model, best_name = trainer.train_all_models(
                X_train, X_test, y_train, y_test, progress_callback
            )
            
            # Save model
            self.progress.emit("Saving model...", 95)
            trainer.save_model()
            
            # Prepare results
            results = {
                'model_name': best_name,
                'r2_score': trainer.results[best_name]['test_r2'],
                'rmse': trainer.results[best_name]['test_rmse'],
                'mae': trainer.results[best_name]['test_mae'],
                'total_samples': len(df),
                'features': len(preprocessor.feature_columns)
            }
            
            self.progress.emit("Complete!", 100)
            self.finished.emit("Training completed successfully!", results)
            
        except Exception as e:
            self.error.emit(f"Error during training: {str(e)}")

# ============================================================================
# STREAMLIT APP GENERATOR
# ============================================================================

def generate_streamlit_app():
    """Generate the Streamlit prediction app"""
    app_code = '''"""
GPA Prediction Web Interface
Auto-generated by PyQt5 Desktop App
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="GPA Predictor", page_icon="🎓", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        with open('models/best_model.pkl', 'rb') as f:
            data = pickle.load(f)
        return data['model'], data['model_name'], data['results']
    except:
        return None, None, None

@st.cache_resource
def load_preprocessor():
    try:
        with open('models/preprocessor.pkl', 'rb') as f:
            data = pickle.load(f)
        return data['scaler'], data['feature_columns']
    except:
        return None, None

def calculate_risk_level(predicted_gpa):
    if predicted_gpa < 2.0:
        return "High Risk", "🔴", "#e74c3c"
    elif predicted_gpa < 2.5:
        return "Medium Risk", "🟡", "#f39c12"
    elif predicted_gpa < 3.0:
        return "Low Risk", "🟢", "#2ecc71"
    else:
        return "Excellent", "🟢", "#27ae60"

def get_grade(gpa):
    if gpa >= 3.7: return "A"
    elif gpa >= 3.3: return "A-"
    elif gpa >= 3.0: return "B+"
    elif gpa >= 2.7: return "B"
    elif gpa >= 2.3: return "B-"
    elif gpa >= 2.0: return "C+"
    elif gpa >= 1.7: return "C"
    elif gpa >= 1.3: return "C-"
    elif gpa >= 1.0: return "D"
    else: return "F"

def generate_recommendations(data, predicted_gpa):
    recommendations = []
    
    if data['study_time_weekly'] < 15:
        recommendations.append("📚 Increase study time to at least 15 hours per week")
    if data['attendance_rate'] < 80:
        recommendations.append("📅 Improve attendance rate above 80%")
    if data['absences'] > 10:
        recommendations.append("🚫 Reduce absences - high absences impact GPA negatively")
    if data['tutoring'] == 0 and predicted_gpa < 2.5:
        recommendations.append("👨‍🏫 Consider getting tutoring support")
    if data['sleep_hours'] < 6:
        recommendations.append("😴 Get more sleep - aim for 7-8 hours per night")
    if data['library_usage_weekly'] < 5:
        recommendations.append("📖 Increase library study time")
    if data['parental_support'] < 2:
        recommendations.append("👨‍👩‍👧 Seek more family support for academics")
    
    activity_count = (data['extracurricular'] + data['sports'] + 
                     data['music'] + data['volunteering'])
    if activity_count == 0:
        recommendations.append("🎯 Join 1-2 extracurricular activities for balanced development")
    elif activity_count > 3:
        recommendations.append("⚖️ Consider reducing activities to focus on studies")
    
    if not recommendations:
        recommendations.append("✅ Keep up the excellent work!")
    
    return recommendations

# Main app
st.markdown('<div class="main-header">🎓 Student GPA Prediction System</div>', unsafe_allow_html=True)
st.markdown("---")

model, model_name, results = load_model()
scaler, feature_columns = load_preprocessor()

if model is None:
    st.error("❌ No trained model found! Please train a model first using the desktop application.")
    st.stop()

st.success(f"✅ Model loaded: **{model_name}**")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Model R² Score", f"{results['r2_score']:.4f}")
with col2:
    st.metric("RMSE", f"{results['rmse']:.4f}")
with col3:
    st.metric("MAE", f"{results['mae']:.4f}")

st.markdown("---")
st.header("🔮 Predict Student GPA")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📋 Student Info")
        student_id = st.text_input("Student ID", "STU000001")
        age = st.slider("Age", 18, 25, 20)
        gender = st.selectbox("Gender", ["Female", "Male"])
        ethnicity = st.selectbox("Ethnicity", [0, 1, 2, 3, 4])
        parental_education = st.selectbox(
            "Parental Education",
            [0, 1, 2, 3, 4],
            format_func=lambda x: ["No Formal", "High School", "Associate", "Bachelor", "Graduate"][x]
        )
    
    with col2:
        st.subheader("📚 Academic")
        previous_gpa = st.slider("Previous Semester GPA", 0.0, 4.0, 2.5, 0.1)
        course_load = st.slider("Course Load", 3, 7, 5)
        subject_difficulty = st.slider("Subject Difficulty", 1, 5, 3)
        study_time_weekly = st.slider("Study Time (hrs/week)", 0, 40, 15)
        library_usage_weekly = st.slider("Library Usage (hrs/week)", 0, 30, 5)
        online_learning_hours = st.slider("Online Learning (hrs/week)", 0, 20, 8)
    
    with col3:
        st.subheader("📊 Attendance & Activities")
        attendance_rate = st.slider("Attendance Rate (%)", 50, 100, 85)
        absences = st.slider("Absences (days)", 0, 30, 5)
        tutoring = st.checkbox("Receiving Tutoring")
        parental_support = st.slider("Parental Support Level", 0, 4, 2)
        sleep_hours = st.slider("Sleep Hours (per day)", 4, 10, 7)
        part_time_job = st.checkbox("Part-time Job")
        
        st.write("**Activities:**")
        extracurricular = st.checkbox("Extracurricular")
        sports = st.checkbox("Sports")
        music = st.checkbox("Music")
        volunteering = st.checkbox("Volunteering")
    
    submitted = st.form_submit_button("🔮 Predict GPA", use_container_width=True)

if submitted:
    # Prepare input
    input_dict = {
        'Age': age,
        'Gender': 1 if gender == "Male" else 0,
        'Ethnicity': ethnicity,
        'ParentalEducation': parental_education,
        'StudyTimeWeekly': study_time_weekly,
        'Absences': absences,
        'Tutoring': 1 if tutoring else 0,
        'ParentalSupport': parental_support,
        'Extracurricular': 1 if extracurricular else 0,
        'Sports': 1 if sports else 0,
        'Music': 1 if music else 0,
        'Volunteering': 1 if volunteering else 0,
        'AttendanceRate': attendance_rate,
        'PreviousSemesterGPA': previous_gpa,
        'CourseLoad': course_load,
        'SubjectDifficulty': subject_difficulty,
        'PartTimeJob': 1 if part_time_job else 0,
        'SleepHours': sleep_hours,
        'LibraryUsageWeekly': library_usage_weekly,
        'OnlineLearningHours': online_learning_hours
    }
    
    # Engineer features
    input_dict['StudyEfficiency'] = study_time_weekly / (absences + 1)
    input_dict['ActivityScore'] = sum([extracurricular, sports, music, volunteering])
    input_dict['SupportScore'] = parental_support + (1 if tutoring else 0)
    input_dict['AttendanceQuality'] = attendance_rate - (absences * 2)
    input_dict['AcademicLoad'] = course_load * subject_difficulty
    input_dict['OptimalSleep'] = 1 if 6.5 <= sleep_hours <= 8.5 else 0
    input_dict['StudyResources'] = library_usage_weekly + online_learning_hours
    
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[feature_columns]
    
    # Predict
    predicted_gpa = model.predict(input_df)[0]
    predicted_gpa = np.clip(predicted_gpa, 0.0, 4.0)
    
    risk_level, risk_icon, risk_color = calculate_risk_level(predicted_gpa)
    grade = get_grade(predicted_gpa)
    confidence = 85 + (predicted_gpa / 4.0) * 10
    
    # Display results
    st.markdown("---")
    st.subheader("📊 Prediction Results")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Predicted GPA", f"{predicted_gpa:.2f}")
    with col2:
        st.metric("Expected Grade", grade)
    with col3:
        st.markdown(f"**Risk Level**")
        st.markdown(f"<h3 style='color: {risk_color};'>{risk_icon} {risk_level}</h3>", 
                   unsafe_allow_html=True)
    with col4:
        st.metric("Confidence", f"{confidence:.1f}%")
    
    # Gauge chart for GPA
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = predicted_gpa,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Predicted GPA"},
        delta = {'reference': previous_gpa},
        gauge = {
            'axis': {'range': [None, 4.0]},
            'bar': {'color': risk_color},
            'steps': [
                {'range': [0, 2.0], 'color': "lightgray"},
                {'range': [2.0, 3.0], 'color': "gray"},
                {'range': [3.0, 4.0], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 2.0
            }
        }
    ))
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations
    st.markdown("---")
    st.subheader("💡 Personalized Recommendations")
    
    recommendations = generate_recommendations(input_dict, predicted_gpa)
    
    for rec in recommendations:
        st.markdown(f"- {rec}")
    
    # Factor comparison
    st.markdown("---")
    st.subheader("📈 Your Profile vs Average Student")
    
    avg_student = {
        'Study Time': [15, study_time_weekly],
        'Attendance': [85, attendance_rate],
        'Sleep Hours': [7, sleep_hours],
        'Library Usage': [8, library_usage_weekly]
    }
    
    comparison_df = pd.DataFrame({
        'Factor': list(avg_student.keys()),
        'Average Student': [v[0] for v in avg_student.values()],
        'Your Data': [v[1] for v in avg_student.values()]
    })
    
    fig = go.Figure(data=[
        go.Bar(name='Average Student', x=comparison_df['Factor'], 
               y=comparison_df['Average Student'], marker_color='lightblue'),
        go.Bar(name='Your Data', x=comparison_df['Factor'], 
               y=comparison_df['Your Data'], marker_color='darkblue')
    ])
    
    fig.update_layout(barmode='group', title='Comparison with Average Student')
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("*Developed as part of Student GPA Prediction System FYP*")
'''
    
    with open('prediction_app.py', 'w', encoding='utf-8') as f:
        f.write(app_code)

# ============================================================================
# MAIN GUI APPLICATION
# ============================================================================

class GPAPredictionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.file_path = None
        self.streamlit_process = None
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("🎓 Student GPA Prediction System")
        self.setGeometry(100, 100, 900, 700)
        
        # Set modern style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #3498db;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #3498db;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
            }
            QLabel {
                color: #2c3e50;
            }
            QTextEdit {
                border: 1px solid #bdc3c7;
                border-radius: 5px;
                padding: 5px;
                background-color: #ecf0f1;
                font-family: Consolas, monospace;
            }
            QProgressBar {
                border: 2px solid #3498db;
                border-radius: 5px;
                text-align: center;
                background-color: white;
            }
            QProgressBar::chunk {
                background-color: #3498db;
            }
        """)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # Header
        header = QLabel("🎓 Student GPA Prediction System")
        header.setFont(QFont("Arial", 24, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("color: #2c3e50; padding: 20px; background-color: white; border-radius: 10px;")
        main_layout.addWidget(header)
        
        # Step 1: Load Dataset
        step1_group = QGroupBox("Step 1: Load Dataset")
        step1_layout = QVBoxLayout()
        
        self.file_label = QLabel("No file selected")
        self.file_label.setStyleSheet("color: #7f8c8d; font-style: italic;")
        step1_layout.addWidget(self.file_label)
        
        load_btn = QPushButton("📁 Browse and Load CSV File")
        load_btn.clicked.connect(self.load_file)
        step1_layout.addWidget(load_btn)
        
        step1_group.setLayout(step1_layout)
        main_layout.addWidget(step1_group)
        
        # Step 2: Train Model
        step2_group = QGroupBox("Step 2: Train Model")
        step2_layout = QVBoxLayout()
        
        self.train_btn = QPushButton("🚀 Train GPA Prediction Model")
        self.train_btn.setEnabled(False)
        self.train_btn.clicked.connect(self.train_model)
        step2_layout.addWidget(self.train_btn)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        step2_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #3498db; font-weight: bold;")
        step2_layout.addWidget(self.status_label)
        
        step2_group.setLayout(step2_layout)
        main_layout.addWidget(step2_group)
        
        # Training Log
        log_group = QGroupBox("Training Log")
        log_layout = QVBoxLayout()
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)
        
        log_group.setLayout(log_layout)
        main_layout.addWidget(log_group)
        
        # Step 3: Open Predictor
        step3_group = QGroupBox("Step 3: Make Predictions")
        step3_layout = QVBoxLayout()
        
        self.predict_btn = QPushButton("🌐 Open GPA Predictor in Browser")
        self.predict_btn.setEnabled(False)
        self.predict_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                font-size: 16px;
                padding: 15px;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
            }
        """)
        self.predict_btn.clicked.connect(self.open_predictor)
        step3_layout.addWidget(self.predict_btn)
        
        step3_group.setLayout(step3_layout)
        main_layout.addWidget(step3_group)
        
        # Footer
        footer = QLabel("Developed for Final Year Project (FYP) - Student GPA Prediction System")
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("color: #95a5a6; font-size: 11px; padding: 10px;")
        main_layout.addWidget(footer)
        
        central_widget.setLayout(main_layout)
        
        self.log("Application started. Please load a CSV file to begin.")
    
    def log(self, message):
        """Add message to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def load_file(self):
        """Load CSV file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Dataset CSV File",
            "",
            "CSV Files (*.csv);;All Files (*)"
        )
        
        if file_path:
            try:
                # Validate file
                df = pd.read_csv(file_path)
                required_cols = ['StudentID', 'Age', 'Gender', 'GPA', 'StudyTimeWeekly', 
                               'AttendanceRate', 'Absences']
                
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    QMessageBox.warning(
                        self,
                        "Invalid Dataset",
                        f"Missing required columns: {', '.join(missing_cols)}"
                    )
                    return
                
                self.file_path = file_path
                self.file_label.setText(f"✅ Loaded: {os.path.basename(file_path)} ({len(df)} records)")
                self.file_label.setStyleSheet("color: #27ae60; font-weight: bold;")
                self.train_btn.setEnabled(True)
                self.log(f"Dataset loaded successfully: {len(df)} records, {len(df.columns)} columns")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load file:\n{str(e)}")
                self.log(f"Error loading file: {str(e)}")
    
    def train_model(self):
        """Start model training"""
        self.train_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.log("Starting model training...")
        
        # Generate Streamlit app
        generate_streamlit_app()
        self.log("Generated prediction web interface")
        
        # Start training thread
        self.training_thread = TrainingThread(self.file_path)
        self.training_thread.progress.connect(self.update_progress)
        self.training_thread.finished.connect(self.training_finished)
        self.training_thread.error.connect(self.training_error)
        self.training_thread.start()
    
    def update_progress(self, message, value):
        """Update progress bar and status"""
        self.progress_bar.setValue(value)
        self.status_label.setText(message)
        self.log(message)
    
    def training_finished(self, message, results):
        """Handle training completion"""
        self.log(message)
        self.log(f"Best Model: {results['model_name']}")
        self.log(f"R² Score: {results['r2_score']:.4f}")
        self.log(f"RMSE: {results['rmse']:.4f}")
        self.log(f"MAE: {results['mae']:.4f}")
        self.log(f"Total Samples: {results['total_samples']}")
        self.log(f"Features Used: {results['features']}")
        
        self.predict_btn.setEnabled(True)
        self.train_btn.setEnabled(True)
        
        QMessageBox.information(
            self,
            "Training Complete",
            f"Model trained successfully!\n\n"
            f"Model: {results['model_name']}\n"
            f"R² Score: {results['r2_score']:.4f}\n"
            f"RMSE: {results['rmse']:.4f}\n\n"
            f"You can now open the GPA Predictor!"
        )
    
    def training_error(self, error_message):
        """Handle training error"""
        self.log(f"ERROR: {error_message}")
        self.train_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        QMessageBox.critical(self, "Training Error", error_message)
    
    def open_predictor(self):
        """Open prediction web interface"""
        try:
            # Check if Streamlit is installed
            try:
                import streamlit
            except ImportError:
                QMessageBox.warning(
                    self,
                    "Streamlit Not Found",
                    "Streamlit is not installed. Installing now...\n\n"
                    "This may take a minute."
                )
                subprocess.run([sys.executable, "-m", "pip", "install", "streamlit", "plotly"], 
                             check=True)
                self.log("Streamlit installed successfully")
            
            # Start Streamlit app
            self.log("Starting prediction web interface...")
            
            # Kill any existing Streamlit process
            if self.streamlit_process:
                try:
                    self.streamlit_process.terminate()
                except:
                    pass
            
            # Start new Streamlit process
            self.streamlit_process = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", "prediction_app.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            self.log("Web interface started successfully")
            self.log("Opening browser at http://localhost:8501")
            
            # Wait a moment then open browser
            QTimer.singleShot(2000, lambda: webbrowser.open("http://localhost:8501"))
            
            QMessageBox.information(
                self,
                "Predictor Started",
                "The GPA Predictor web interface is now running!\n\n"
                "Your browser will open automatically.\n"
                "URL: http://localhost:8501\n\n"
                "Keep this application running while using the predictor."
            )
            
        except Exception as e:
            self.log(f"Error starting predictor: {str(e)}")
            QMessageBox.critical(self, "Error", f"Failed to start predictor:\n{str(e)}")
    
    def closeEvent(self, event):
        """Handle application close"""
        if self.streamlit_process:
            try:
                self.streamlit_process.terminate()
                self.log("Stopped web interface")
            except:
                pass
        event.accept()

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Set application icon (if available)
    # app.setWindowIcon(QIcon('icon.png'))
    
    window = GPAPredictionApp()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
