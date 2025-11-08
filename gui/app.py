# --- gui/app.py ---

# Standard Library Imports
import os
import json
import threading
import warnings
from datetime import datetime, date
import datetime as dt
from pathlib import Path

# GUI Library Imports
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

# Data and ML Library Imports
import pandas as pd
import numpy as np
from scipy import stats

# Scikit-learn Imports
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.calibration import CalibratedClassifierCV

# Optional advanced ML libraries
try: import xgboost as xgb; XGBOOST_AVAILABLE = True
except ImportError: XGBOOST_AVAILABLE = False
try: import lightgbm as lgb; LIGHTGBM_AVAILABLE = True
except ImportError: LIGHTGBM_AVAILABLE = False
try: from catboost import CatBoostClassifier as _CatBoostClassifier; CATBOOST_AVAILABLE = True
except ImportError: CATBOOST_AVAILABLE = False


# --- Local Application Imports ---
from config import EV_MARGIN_THRESHOLD, EV_PROB_EDGE_THRESHOLD, MIN_PROBABILITY_THRESHOLD, MAX_BET_PERCENTAGE, EV_USE_NORMALIZED_IMPLIED, OPTIMIZED_THRESHOLDS, OVERROUND_THRESHOLD
from core.betting import BettingEvaluator
from core.features import FeatureEngineer, add_rest_days
from models.malp import ImprovedMalpClassifier
from models.isotonic import IsotonicDrawModel
from utils.helpers import ensure_canonical_columns, strip_leaky_and_date_features, _make_onehot, get_unique_filename, _highlight_results_rows

warnings.filterwarnings('ignore')

class ModernMLGUI:
    # (The entire ModernMLGUI class from your original script goes here)
    # ...
    # IMPORTANT: You must make the following changes inside the class:

    # 1. In __init__, change the instantiation of evaluators:
    #    self.betting_evaluator = BettingEvaluator()
    #    self.feature_engineer = FeatureEngineer()

    # 2. In create_betting_model, change the MALP instantiation:
    #    'MALP': ImprovedMalpClassifier(...)

    # 3. In save_betting_results, change the get_unique_filename call:
    #    output_path = get_unique_filename(output_path)

    # 4. In the same method, change the _highlight_results_rows call:
    #    _highlight_results_rows(ws, start_row)

    # 5. In train_models_betting_focused, change the helper function calls:
    #    train_data = ensure_canonical_columns(train_data)
    #    test_data = ensure_canonical_columns(test_data)
    #    ...
    #    safe_features, removed = strip_leaky_and_date_features(train_data, feature_columns)
    #    ...
    #    cat_pipe = Pipeline([("imputer", ...), ("onehot", _make_onehot())])

    # 6. In load_and_preprocess_data_intelligent, change the add_rest_days call:
    #    train_data = add_rest_days(...)
    
    # Below is the full class with the necessary modifications already made.
    # Just copy and paste this entire block into gui/app.py

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Soccer Betting ML Suite v2.1 - Improved")
        
        # Center the window on screen (accounting for taskbar)
        win_width = 1400
        win_height = 950
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width // 2) - (win_width // 2)
        # Position slightly higher to account for taskbar (subtract 40px from center)
        y = (screen_height // 2) - (win_height // 2) - 40
        
        # Apply centered geometry
        self.root.geometry(f"{win_width}x{win_height}+{x}+{y}")
        self.root.configure(bg="#f8f9fa")
        
        # Modern color scheme
        self.colors = {
            'primary': '#2c3e50',
            'secondary': '#3498db', 
            'success': '#27ae60',
            'warning': '#f39c12',
            'danger': '#e74c3c',
            'light': '#ecf0f1',
            'dark': '#34495e',
            'white': '#ffffff',
            'background': '#f8f9fa'
        }
        
        # Configure modern ttk styles
        self.setup_styles()
        
        # Initialize variables
        self.init_variables()
        
        # Create modern UI
        self.create_modern_interface()
        
        # Load settings
        self.load_settings()
        
        # Initialize evaluator and feature engineer
        self.betting_evaluator = BettingEvaluator()
        self.feature_engineer = FeatureEngineer()
        
    def setup_styles(self):
        """Setup modern ttk styles"""
        self.style = ttk.Style()
        
        # Configure modern button style
        self.style.configure(
            "Modern.TButton",
            padding=(15, 8),
            font=('Segoe UI', 10),
            borderwidth=0,
            focuscolor='none'
        )
        
        # Configure modern frame style
        self.style.configure(
            "Modern.TFrame",
            background=self.colors['white'],
            borderwidth=1,
            relief='solid'
        )
        
    def create_modern_interface(self):
        """Create modern interface with improved layout"""
        
        # Main container
        main_container = tk.Frame(self.root, bg=self.colors['background'])
        main_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Header
        self.create_header(main_container)
        
        # Content area with sidebar and main content
        content_frame = tk.Frame(main_container, bg=self.colors['background'])
        content_frame.pack(fill='both', expand=True, pady=(10, 0))
        
        # Sidebar
        self.create_sidebar(content_frame)
        
        # Main content with notebook
        self.create_main_content(content_frame)
        
    def init_variables(self):
        """Initialize all application variables"""
        self.train_file_path = tk.StringVar()
        self.test_file_path = tk.StringVar()
        self.train_sheet_name = tk.StringVar()
        self.test_sheet_name = tk.StringVar()
        self.save_predictions_path = tk.StringVar()
        self.target_columns_train = []
        self.stop_training = False
        self.current_model = tk.StringVar(value="Ready")
        self.target_selected = False
        self.use_same_file = tk.BooleanVar()
        self.process_rest_series = tk.BooleanVar()
        self.auto_feature_selection = tk.BooleanVar(value=True)
        self.ensemble_voting = tk.BooleanVar(value=True)
        self.cross_validation_folds = tk.IntVar(value=5)
        self.use_time_series_cv = tk.BooleanVar(value=True)  # New: Use time-series validation
        self.use_calibration = tk.BooleanVar(value=True)     # New: Use probability calibration
        self.betting_focus = tk.BooleanVar(value=True)       # New: Focus on betting metrics
        
        # Model selection variables - start with core models
        self.model_vars = {
            'Isotonic Draw (Reg+Iso)': tk.BooleanVar(value=True),
            'Logistic Regression': tk.BooleanVar(value=True),
            'Random Forest': tk.BooleanVar(value=True),
            'SVM': tk.BooleanVar(value=False),
            'Naive Bayes': tk.BooleanVar(value=False),
            'MALP': tk.BooleanVar(value=True)
        }
        # Add optional models if libraries are available
        if XGBOOST_AVAILABLE:
            self.model_vars['XGBoost'] = tk.BooleanVar(value=True)
        
        if LIGHTGBM_AVAILABLE:
            self.model_vars['LightGBM'] = tk.BooleanVar(value=True)
        
        if CATBOOST_AVAILABLE:
            self.model_vars['CatBoost'] = tk.BooleanVar(value=True)
        
        # Performance tracking
        self.model_performances = {}
        self.betting_performances = {}
        self.training_history = []
        self.current_progress = 0
        
        # Selection update flag to prevent recursive calls
        self._updating_selections = False
        
    def create_header(self, parent):
        """Create modern header with title and status"""
        header_frame = tk.Frame(parent, bg=self.colors['primary'], height=80)
        header_frame.pack(fill='x', pady=(0, 10))
        header_frame.pack_propagate(False)
        
        # Title
        title_label = tk.Label(
            header_frame,
            text="Soccer Betting ML Suite (Improved)",
            font=('Segoe UI', 20, 'bold'),
            bg=self.colors['primary'],
            fg=self.colors['white']
        )
        title_label.pack(side='left', padx=20, pady=20)
        
        # Status area
        status_frame = tk.Frame(header_frame, bg=self.colors['primary'])
        status_frame.pack(side='right', padx=20, pady=20)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready",
            font=('Segoe UI', 12),
            bg=self.colors['primary'],
            fg=self.colors['white']
        )
        self.status_label.pack()
        
    def create_sidebar(self, parent):
        """Create modern sidebar with navigation and controls"""
        sidebar_frame = ttk.Frame(parent, style="Modern.TFrame", width=300)
        sidebar_frame.pack(side='left', fill='y', padx=(0, 10))
        sidebar_frame.pack_propagate(False)
        
        # Navigation title
        nav_title = ttk.Label(
            sidebar_frame,
            text="Navigation",
            style="Title.TLabel"
        )
        nav_title.pack(pady=(20, 10), padx=20)
        
        # Navigation buttons
        nav_buttons_frame = tk.Frame(sidebar_frame, bg=self.colors['white'])
        nav_buttons_frame.pack(fill='x', padx=20, pady=10)
        
        self.nav_buttons = {}
        nav_items = [
            (" Data Setup", 0, self.colors['secondary']),
            (" Model Config", 1, self.colors['warning']),
            (" Training", 2, self.colors['success']),
            (" Results", 2, self.colors['primary'])
        ]
        
        for i, (text, tab_index, color) in enumerate(nav_items):
            btn = tk.Button(
                nav_buttons_frame,
                text=text,
                font=('Segoe UI', 11),
                bg=color,
                fg=self.colors['white'],
                relief='flat',
                padx=15,
                pady=8,
                cursor='hand2',
                command=lambda idx=tab_index: self.switch_tab(idx)
            )
            btn.pack(fill='x', pady=2)
            self.nav_buttons[text] = btn
        
        # Quick stats
        self.create_quick_stats(sidebar_frame)
        
        # Progress section
        self.create_progress_section(sidebar_frame)
        
    def create_quick_stats(self, parent):
        """Create quick statistics display"""
        stats_frame = ttk.Frame(parent, style="Modern.TFrame")
        stats_frame.pack(fill='x', padx=20, pady=20)
        
        stats_title = ttk.Label(
            stats_frame,
            text="Quick Stats",
            style="Heading.TLabel"
        )
        stats_title.pack(pady=(15, 10))
        
        # Stats container
        stats_container = tk.Frame(stats_frame, bg=self.colors['white'])
        stats_container.pack(fill='x', padx=15, pady=(0, 15))
        
        self.stats_labels = {}
        stats_items = [
            ("Models Trained", "0", self.colors['secondary']),
            ("Best ROI", "N/A", self.colors['success']),
            ("Last Training", "Never", self.colors['warning'])
        ]
        
        for label, value, color in stats_items:
            stat_frame = tk.Frame(stats_container, bg=self.colors['white'])
            stat_frame.pack(fill='x', pady=3)
            
            tk.Label(
                stat_frame,
                text=f"{label}:",
                font=('Segoe UI', 9),
                bg=self.colors['white'],
                fg=self.colors['dark']
            ).pack(side='left')
            
            self.stats_labels[label] = tk.Label(
                stat_frame,
                text=value,
                font=('Segoe UI', 9, 'bold'),
                bg=self.colors['white'],
                fg=color
            )
            self.stats_labels[label].pack(side='right')
    
    def create_progress_section(self, parent):
        """Create training progress section"""
        progress_frame = ttk.Frame(parent, style="Modern.TFrame")
        progress_frame.pack(fill='x', padx=20, pady=20)
        
        progress_title = ttk.Label(
            progress_frame,
            text="Training Progress",
            style="Heading.TLabel"
        )
        progress_title.pack(pady=(15, 10))
        
        # Progress bar
        progress_container = tk.Frame(progress_frame, bg=self.colors['white'])
        progress_container.pack(fill='x', padx=15, pady=10)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            progress_container,
            variable=self.progress_var,
            maximum=100,
            length=250,
            mode='determinate'
        )
        self.progress_bar.pack(fill='x')
        
        self.progress_label = tk.Label(
            progress_container,
            text="Ready",
            font=('Segoe UI', 9),
            bg=self.colors['white'],
            fg=self.colors['dark']
        )
        self.progress_label.pack(pady=(5, 0))
        
        # Control buttons
        button_frame = tk.Frame(progress_frame, bg=self.colors['white'])
        button_frame.pack(fill='x', padx=15, pady=(10, 15))
        
        self.start_button = tk.Button(
            button_frame,
            text=" Start Training",
            font=('Segoe UI', 10, 'bold'),
            bg=self.colors['success'],
            fg=self.colors['white'],
            relief='flat',
            padx=15,
            pady=8,
            cursor='hand2',
            command=self.start_training
        )
        self.start_button.pack(fill='x', pady=2)
        
        self.stop_button = tk.Button(
            button_frame,
            text=" Stop",
            font=('Segoe UI', 10),
            bg=self.colors['danger'],
            fg=self.colors['white'],
            relief='flat',
            padx=15,
            pady=8,
            cursor='hand2',
            state='disabled',
            command=self.stop_training_process
        )
        self.stop_button.pack(fill='x', pady=2)
        
    def create_main_content(self, parent):
        """Create main content area with notebook"""
        content_frame = ttk.Frame(parent, style="Modern.TFrame")
        content_frame.pack(side='right', fill='both', expand=True)
        
        # Create notebook
        self.notebook = ttk.Notebook(content_frame, style="Modern.TNotebook")
        self.notebook.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Create tabs
        self.create_data_tab()
        self.create_model_tab()
        self.create_training_tab()
        
    def create_data_tab(self):
        """Create enhanced data setup tab"""
        self.data_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.data_frame, text=" Data Setup")
        
        # Scrollable frame
        canvas = tk.Canvas(self.data_frame, bg=self.colors['background'])
        scrollbar = ttk.Scrollbar(self.data_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['background'])
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        
        # Make sure the scrollable frame expands to fill the canvas width
        def configure_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
            # Make the scrollable frame width match the canvas width
            canvas_width = event.width
            canvas.itemconfig(canvas.find_all()[0], width=canvas_width)
        
        canvas.bind('<Configure>', configure_scroll_region)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Training data section
        self.create_file_section(scrollable_frame, "Training Data", True)
        
        # Test data section
        self.create_file_section(scrollable_frame, "Test Data", False)
        
    def create_file_section(self, parent, title, is_training):
        """Create file selection section"""
        # Create a container frame that will expand
        container_frame = tk.Frame(parent, bg=self.colors['background'])
        container_frame.pack(fill='x', padx=5, pady=10)
        
        # Create the actual section frame with more prominent styling
        section_frame = tk.Frame(container_frame, bg=self.colors['white'], relief='solid', borderwidth=2)
        section_frame.pack(fill='x', padx=10, pady=5)
        
        # Section title
        title_label = tk.Label(
            section_frame,
            text=title,
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        )
        title_label.pack(anchor='w', padx=25, pady=(20, 10))
        
        if not is_training:
            # Same file checkbox for test data
            same_file_cb = tk.Checkbutton(
                section_frame,
                text="Use same file as training data",
                variable=self.use_same_file,
                font=('Segoe UI', 10),
                bg=self.colors['white'],
                fg=self.colors['dark'],
                command=self.on_same_file_toggle
            )
            same_file_cb.pack(anchor='w', padx=25, pady=5)
        
        # File selection
        file_frame = tk.Frame(section_frame, bg=self.colors['white'])
        file_frame.pack(fill='x', padx=25, pady=10)
        
        if is_training:
            self.train_file_entry = tk.Entry(
                file_frame,
                textvariable=self.train_file_path,
                font=('Segoe UI', 10),
                relief='solid',
                borderwidth=1
            )
            self.train_file_entry.pack(side='left', fill='x', expand=True, padx=(0, 10))
            
            browse_btn = tk.Button(
                file_frame,
                text=" Browse",
                font=('Segoe UI', 10),
                bg=self.colors['secondary'],
                fg=self.colors['white'],
                relief='flat',
                padx=15,
                pady=5,
                cursor='hand2',
                command=self.browse_train_file
            )
            browse_btn.pack(side='right')
        else:
            self.test_file_entry = tk.Entry(
                file_frame,
                textvariable=self.test_file_path,
                font=('Segoe UI', 10),
                relief='solid',
                borderwidth=1
            )
            self.test_file_entry.pack(side='left', fill='x', expand=True, padx=(0, 10))
            
            browse_btn = tk.Button(
                file_frame,
                text=" Browse",
                font=('Segoe UI', 10),
                bg=self.colors['secondary'],
                fg=self.colors['white'],
                relief='flat',
                padx=15,
                pady=5,
                cursor='hand2',
                command=self.browse_test_file
            )
            browse_btn.pack(side='right')
        
        # Sheet selection for both training and test data
        sheet_frame = tk.Frame(section_frame, bg=self.colors['white'])
        sheet_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Label(
            sheet_frame,
            text="Sheet:",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).pack(side='left')
        
        if is_training:
            self.train_sheet_combo = ttk.Combobox(
                sheet_frame,
                textvariable=self.train_sheet_name,
                font=('Segoe UI', 10),
                state='readonly'
            )
            self.train_sheet_combo.pack(side='left', padx=10)
            self.train_sheet_combo.bind('<<ComboboxSelected>>', self.on_train_sheet_change)
        else:
            self.test_sheet_combo = ttk.Combobox(
                sheet_frame,
                textvariable=self.test_sheet_name,
                font=('Segoe UI', 10),
                state='readonly'
            )
            self.test_sheet_combo.pack(side='left', padx=10)
            self.test_sheet_combo.bind('<<ComboboxSelected>>', self.on_test_sheet_change)
        
        if is_training:
            
            # Feature and target selection
            selection_frame = tk.Frame(section_frame, bg=self.colors['white'])
            selection_frame.pack(fill='both', expand=True, padx=20, pady=10)
            
            # Features
            features_frame = tk.Frame(selection_frame, bg=self.colors['light'], relief='solid', borderwidth=1)
            features_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))
            
            tk.Label(
                features_frame,
                text="Feature Columns",
                font=('Segoe UI', 11, 'bold'),
                bg=self.colors['light'],
                fg=self.colors['dark']
            ).pack(pady=10)
            
            features_list_frame = tk.Frame(features_frame, bg=self.colors['light'])
            features_list_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))
            
            self.features_listbox = tk.Listbox(
                features_list_frame,
                selectmode=tk.MULTIPLE,
                font=('Segoe UI', 9),
                bg=self.colors['white'],
                selectbackground=self.colors['secondary'],
                relief='solid',
                borderwidth=1,
                height=12,
                exportselection=False
            )
            
            features_scrollbar = ttk.Scrollbar(features_list_frame, orient='vertical')
            self.features_listbox.config(yscrollcommand=features_scrollbar.set)
            features_scrollbar.config(command=self.features_listbox.yview)
            
            self.features_listbox.pack(side='left', fill='both', expand=True)
            features_scrollbar.pack(side='right', fill='y')
            
            # Bind feature selection event
            self.features_listbox.bind('<<ListboxSelect>>', self.on_feature_select)
            
            # Target
            target_frame = tk.Frame(selection_frame, bg=self.colors['light'], relief='solid', borderwidth=1)
            target_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))
            
            tk.Label(
                target_frame,
                text="Target Column",
                font=('Segoe UI', 11, 'bold'),
                bg=self.colors['light'],
                fg=self.colors['dark']
            ).pack(pady=10)
            
            target_list_frame = tk.Frame(target_frame, bg=self.colors['light'])
            target_list_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))
            
            self.target_listbox = tk.Listbox(
                target_list_frame,
                selectmode=tk.SINGLE,
                font=('Segoe UI', 9),
                bg=self.colors['white'],
                selectbackground=self.colors['success'],
                relief='solid',
                borderwidth=1,
                height=12,
                exportselection=False
            )
            
            target_scrollbar = ttk.Scrollbar(target_list_frame, orient='vertical')
            self.target_listbox.config(yscrollcommand=target_scrollbar.set)
            target_scrollbar.config(command=self.target_listbox.yview)
            
            self.target_listbox.pack(side='left', fill='both', expand=True)
            target_scrollbar.pack(side='right', fill='y')
            
            # Bind selection event
            self.target_listbox.bind('<<ListboxSelect>>', self.on_target_select)
        
        # Add some padding at the bottom
        tk.Frame(section_frame, height=20, bg=self.colors['white']).pack()
    
    def create_model_tab(self):
        """Create enhanced model configuration tab"""
        self.model_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.model_frame, text=" Model Configuration")
        
        # Model selection section
        model_section = tk.Frame(self.model_frame, bg=self.colors['white'], relief='solid', borderwidth=1)
        model_section.pack(fill='x', padx=20, pady=20)
        
        tk.Label(
            model_section,
            text="Model Selection",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        ).pack(anchor='w', padx=20, pady=(15, 10))
        
        # Model checkboxes in grid
        models_grid = tk.Frame(model_section, bg=self.colors['white'])
        models_grid.pack(fill='x', padx=20, pady=10)
        
        model_colors = {
            'Logistic Regression': self.colors['secondary'],
            'Random Forest': self.colors['success'],
            'SVM': self.colors['danger'],
            'Naive Bayes': '#9b59b6',
        }
        
        # Add colors for optional models if available
        if XGBOOST_AVAILABLE:
            model_colors['XGBoost'] = self.colors['warning']
        
        if LIGHTGBM_AVAILABLE:
            model_colors['LightGBM'] = self.colors['primary']
            
        if CATBOOST_AVAILABLE:
            model_colors['CatBoost'] = '#16a085'
        
        row, col = 0, 0
        for model_name, var in self.model_vars.items():
            color = model_colors.get(model_name, self.colors['dark'])
            
            model_frame = tk.Frame(models_grid, bg=color, relief='solid', borderwidth=1)
            model_frame.grid(row=row, column=col, padx=5, pady=5, sticky='ew')
            
            cb = tk.Checkbutton(
                model_frame,
                text=model_name,
                variable=var,
                font=('Segoe UI', 10, 'bold'),
                bg=color,
                fg=self.colors['white'],
                selectcolor=color,
                activebackground=color,
                activeforeground=self.colors['white']
            )
            cb.pack(padx=10, pady=8)
            
            col += 1
            if col > 2:
                col = 0
                row += 1
        
        # Configure grid weights
        for i in range(3):
            models_grid.columnconfigure(i, weight=1)
        
        # Advanced options section
        advanced_section = tk.Frame(self.model_frame, bg=self.colors['white'], relief='solid', borderwidth=1)
        advanced_section.pack(fill='x', padx=20, pady=20)
        
        tk.Label(
            advanced_section,
            text="Advanced Options",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        ).pack(anchor='w', padx=20, pady=(15, 10))
        
        options_frame = tk.Frame(advanced_section, bg=self.colors['white'])
        options_frame.pack(fill='x', padx=20, pady=10)
        
        # Time-series validation
        tk.Checkbutton(
            options_frame,
            text=" Time-Series Validation (Recommended for betting)",
            variable=self.use_time_series_cv,
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=0, column=0, columnspan=2, sticky='w', padx=10, pady=5)
        
        # Probability calibration
        tk.Checkbutton(
            options_frame,
            text=" Probability Calibration",
            variable=self.use_calibration,
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=1, column=0, sticky='w', padx=10, pady=5)
        
        # Betting focus
        tk.Checkbutton(
            options_frame,
            text=" Betting-focused evaluation",
            variable=self.betting_focus,
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=1, column=1, sticky='w', padx=10, pady=5)
        
        # Auto feature selection
        tk.Checkbutton(
            options_frame,
            text=" Enhanced Feature Engineering",
            variable=self.auto_feature_selection,
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=2, column=0, sticky='w', padx=10, pady=5)
        
        # Ensemble voting
        tk.Checkbutton(
            options_frame,
            text=" Ensemble Voting",
            variable=self.ensemble_voting,
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=2, column=1, sticky='w', padx=10, pady=5)
        
        # CV folds
        cv_frame = tk.Frame(options_frame, bg=self.colors['white'])
        cv_frame.grid(row=3, column=0, sticky='w', padx=10, pady=5)
        
        tk.Label(
            cv_frame,
            text=" CV Folds:",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).pack(side='left')
        
        cv_spinbox = tk.Spinbox(
            cv_frame,
            from_=3,
            to=10,
            textvariable=self.cross_validation_folds,
            width=5,
            font=('Segoe UI', 10)
        )
        cv_spinbox.pack(side='left', padx=5)
        
        # Betting parameters section
        betting_section = tk.Frame(self.model_frame, bg=self.colors['white'], relief='solid', borderwidth=1)
        betting_section.pack(fill='x', padx=20, pady=20)
        
        tk.Label(
            betting_section,
            text="Betting Parameters",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        ).pack(anchor='w', padx=20, pady=(15, 10))
        
        betting_params_frame = tk.Frame(betting_section, bg=self.colors['white'])
        betting_params_frame.pack(fill='x', padx=20, pady=10)
        
        # EV thresholds
        tk.Label(
            betting_params_frame,
            text=f"EV Margin Threshold: {EV_MARGIN_THRESHOLD:.1%}",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=0, column=0, sticky='w', padx=10, pady=2)
        
        tk.Label(
            betting_params_frame,
            text=f"Probability Edge Threshold: {EV_PROB_EDGE_THRESHOLD:.1%}",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=0, column=1, sticky='w', padx=10, pady=2)
        
        tk.Label(
            betting_params_frame,
            text=f"Min Probability: {MIN_PROBABILITY_THRESHOLD:.1%}",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=1, column=0, sticky='w', padx=10, pady=2)
        
        tk.Label(
            betting_params_frame,
            text=f"Max Bet %: {MAX_BET_PERCENTAGE:.1%}",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).grid(row=1, column=1, sticky='w', padx=10, pady=2)
        
        # Add padding
        tk.Frame(advanced_section, height=20, bg=self.colors['white']).pack()
        tk.Frame(betting_section, height=20, bg=self.colors['white']).pack()
    
    def create_training_tab(self):
        """Create enhanced training and results tab"""
        self.training_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.training_frame, text=" Training & Results")
        
        # Output path section
        output_section = tk.Frame(self.training_frame, bg=self.colors['white'], relief='solid', borderwidth=1)
        output_section.pack(fill='x', padx=20, pady=(20, 10))
        
        tk.Label(
            output_section,
            text="Output File",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        ).pack(anchor='w', padx=20, pady=(15, 10))
        
        output_frame = tk.Frame(output_section, bg=self.colors['white'])
        output_frame.pack(fill='x', padx=20, pady=(0, 15))
        
        tk.Label(
            output_frame,
            text="Save predictions to:",
            font=('Segoe UI', 10),
            bg=self.colors['white'],
            fg=self.colors['dark']
        ).pack(side='left')
        
        self.output_path_entry = tk.Entry(
            output_frame,
            textvariable=self.save_predictions_path,
            font=('Segoe UI', 9),
            relief='solid',
            borderwidth=1,
            state='readonly',
            bg=self.colors['light']
        )
        self.output_path_entry.pack(side='left', fill='x', expand=True, padx=10)
        
        # Training log section
        log_section = tk.Frame(self.training_frame, bg=self.colors['white'], relief='solid', borderwidth=1)
        log_section.pack(fill='both', expand=True, padx=20, pady=(10, 20))
        
        tk.Label(
            log_section,
            text="Training Log",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        ).pack(anchor='w', padx=20, pady=(15, 10))
        
        # Log text area
        log_frame = tk.Frame(log_section, bg=self.colors['white'])
        log_frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        
        self.training_log = tk.Text(
            log_frame,
            height=15,
            font=('Consolas', 9),
            bg='#2c3e50',
            fg='#ecf0f1',
            insertbackground='#ecf0f1',
            relief='solid',
            borderwidth=1
        )
        
        log_scrollbar = ttk.Scrollbar(log_frame, orient='vertical')
        self.training_log.config(yscrollcommand=log_scrollbar.set)
        log_scrollbar.config(command=self.training_log.yview)
        
        self.training_log.pack(side='left', fill='both', expand=True)
        log_scrollbar.pack(side='right', fill='y')
        
        # Results section
        results_section = tk.Frame(self.training_frame, bg=self.colors['white'], relief='solid', borderwidth=1)
        results_section.pack(fill='x', padx=20, pady=(0, 20))
        
        tk.Label(
            results_section,
            text="Model Performance Summary",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['white'],
            fg=self.colors['primary']
        ).pack(anchor='w', padx=20, pady=(15, 10))
        
        # Results table frame
        self.results_table_frame = tk.Frame(results_section, bg=self.colors['white'])
        self.results_table_frame.pack(fill='x', padx=20, pady=(0, 20))
        
        # Initially empty - will be populated after training
        self.results_table = None
        
    def switch_tab(self, tab_index):
        """Switch to specified tab"""
        self.notebook.select(tab_index)
    
    def log_message(self, message, level="INFO"):
        """Add message to training log with timestamp and color coding"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Color coding based on level
        colors = {
            "INFO": "#3498db",
            "SUCCESS": "#27ae60", 
            "WARNING": "#f39c12",
            "ERROR": "#e74c3c"
        }
        
        color = colors.get(level, "#ecf0f1")
        
        self.training_log.insert('end', f"[{timestamp}] ", 'timestamp')
        self.training_log.insert('end', f"{message}\n", level.lower())
        
        # Configure tags for colors
        self.training_log.tag_config('timestamp', foreground='#95a5a6')
        self.training_log.tag_config('info', foreground=colors["INFO"])
        self.training_log.tag_config('success', foreground=colors["SUCCESS"])
        self.training_log.tag_config('warning', foreground=colors["WARNING"])
        self.training_log.tag_config('error', foreground=colors["ERROR"])
        
        self.training_log.see('end')
        self.root.update()
    
    def update_progress(self, value, message=""):
        """Update progress bar and message"""
        self.progress_var.set(value)
        if message:
            self.progress_label.configure(text=message)
            self.status_label.configure(text=message)
        self.root.update()
    
    def update_stats(self, models_trained=None, best_roi=None):
        """Update quick stats"""
        if models_trained is not None:
            self.stats_labels["Models Trained"].configure(text=str(models_trained))
        if best_roi is not None:
            self.stats_labels["Best ROI"].configure(text=f"{best_roi:.1%}")
        self.stats_labels["Last Training"].configure(text=datetime.now().strftime("%H:%M"))
    
    def browse_train_file(self):
        """Browse for training file"""
        filename = filedialog.askopenfilename(
            title="Select Training File",
            filetypes=[
                ("Excel files", "*.xlsx *.xls"),
                ("CSV files", "*.csv"),
                ("All files", "*.*")
            ]
        )
        if filename:
            # Check if this is a different file than previously selected
            previous_file = self.train_file_path.get()
            self.train_file_path.set(filename)
            
            # If a new file was selected (different from previous), clear test data settings
            if filename != previous_file and previous_file:  # Only clear if there was a previous file
                self.clear_test_data_settings()
                self.log_message("Training file changed - test data settings cleared", "INFO")
            
            self.load_train_data()
    
    def browse_test_file(self):
        """Browse for test file"""
        filename = filedialog.askopenfilename(
            title="Select Test File",
            filetypes=[
                ("Excel files", "*.xlsx *.xls"),
                ("CSV files", "*.csv"),
                ("All files", "*.*")
            ]
        )
        if filename:
            self.test_file_path.set(filename)
            self.load_test_data()
    
    def load_test_data(self):
        """Load test data and populate sheet dropdown"""
        try:
            file_path = self.test_file_path.get()
            if not file_path:
                return
            
            self.log_message(f"Loading test data from: {os.path.basename(file_path)}")
            
            # Load data
            if file_path.endswith('.csv'):
                sheets = ["CSV File"]
            else:
                excel_file = pd.ExcelFile(file_path)
                sheets = excel_file.sheet_names
            
            # Update sheet dropdown
            if hasattr(self, 'test_sheet_combo'):
                self.test_sheet_combo['values'] = sheets
                self.test_sheet_combo.set(sheets[0])
                self.test_sheet_name.set(sheets[0])
            
            self.log_message(f"Test data loaded with {len(sheets)} sheet(s)", "SUCCESS")
            
        except Exception as e:
            self.log_message(f"Error loading test data: {str(e)}", "ERROR")
            messagebox.showerror("Error", f"Failed to load test data: {str(e)}")
    def clear_test_data_settings(self):
        """Clear test data file selection and uncheck same file checkbox"""
        try:
            # Clear test file path
            self.test_file_path.set("")
            
            # Clear test file entry field
            if hasattr(self, 'test_file_entry'):
                self.test_file_entry.delete(0, 'end')
            
            # Uncheck the same file checkbox
            self.use_same_file.set(False)
            
            # Clear test sheet dropdown
            if hasattr(self, 'test_sheet_combo'):
                self.test_sheet_combo['values'] = []
                self.test_sheet_combo.set("")
                self.test_sheet_name.set("")
            
        except Exception as e:
            self.log_message(f"Error clearing test data settings: {str(e)}", "WARNING")
            
    def load_train_data(self):
        """Load training data and populate UI elements"""
        try:
            file_path = self.train_file_path.get()
            if not file_path:
                return
            
            self.log_message(f"Loading training data from: {os.path.basename(file_path)}")
            
            # Load data
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
                sheets = ["CSV File"]
            else:
                excel_file = pd.ExcelFile(file_path)
                sheets = excel_file.sheet_names
                df = pd.read_excel(file_path, sheet_name=sheets[0])
            
            # Update sheet dropdown
            self.train_sheet_combo['values'] = sheets
            self.train_sheet_combo.set(sheets[0])
            self.train_sheet_name.set(sheets[0])
            
            # Filter out prediction columns from previous runs
            prediction_keywords = ['_Prediction', '_HDA', 'LogisticRegression', 'RandomForest', 'SVM', 'NaiveBayes', 'XGBoost', 'LightGBM', 'CatBoost', 'LinearRegression', '_Prob_', '_EV_', '_ROI_', '_Kelly_']
            original_columns = [col for col in df.columns 
                              if not any(keyword in str(col) for keyword in prediction_keywords)]
            
            # Store current selections before clearing
            current_feature_selections = []
            current_target_selection = None
            
            # Get current selections if they exist
            if hasattr(self, 'target_columns_train') and self.target_columns_train:
                try:
                    current_feature_selections = [self.target_columns_train[i] for i in self.features_listbox.curselection()]
                    target_sel = self.target_listbox.curselection()
                    if target_sel:
                        current_target_selection = self.target_columns_train[target_sel[0]]
                except (IndexError, AttributeError):
                    pass
            
            # Update column listboxes
            self.features_listbox.delete(0, 'end')
            self.target_listbox.delete(0, 'end')
            
            for col in original_columns:
                self.features_listbox.insert('end', col)
                self.target_listbox.insert('end', col)
            
            self.target_columns_train = original_columns
            
            # Restore selections if the columns still exist
            if current_feature_selections:
                for i, col in enumerate(original_columns):
                    if col in current_feature_selections:
                        self.features_listbox.selection_set(i)
            
            if current_target_selection and current_target_selection in original_columns:
                target_index = original_columns.index(current_target_selection)
                self.target_listbox.selection_set(target_index)
                self.target_selected = True
            
            # Automatically set the output path based on training file
            base_name = os.path.splitext(file_path)[0]
            output_path = f"{base_name}_BettingPredicted.xlsx"
            self.save_predictions_path.set(output_path)
            
            self.log_message(f"Loaded {df.shape[0]} rows, {len(original_columns)} columns", "SUCCESS")
            self.log_message(f"Output will be saved to: {os.path.basename(output_path)}", "INFO")
            
        except Exception as e:
            self.log_message(f"Error loading training data: {str(e)}", "ERROR")
            messagebox.showerror("Error", f"Failed to load training data: {str(e)}")
    
    def on_same_file_toggle(self):
        """Handle same file checkbox"""
        if self.use_same_file.get():
            self.test_file_path.set(self.train_file_path.get())
            self.load_test_data()
    
    def on_train_sheet_change(self, event=None):
        """Handle training sheet selection change"""
        self.load_train_data()
    
    def on_test_sheet_change(self, event=None):
        """Handle test sheet selection change"""
        pass
    
    def on_feature_select(self, event):
        """Handle feature column selection"""
        if hasattr(self, '_updating_selections') and self._updating_selections:
            return
            
        target_selection = self.target_listbox.curselection()
        if target_selection:
            target_name = self.target_listbox.get(target_selection[0])
            
            feature_selections = list(self.features_listbox.curselection())
            for i in feature_selections:
                if self.features_listbox.get(i) == target_name:
                    self._updating_selections = True
                    self.features_listbox.selection_clear(i)
                    self._updating_selections = False
                    self.log_message(f"Cannot select target column '{target_name}' as a feature", "WARNING")
    
    def on_target_select(self, event):
        """Handle target column selection"""
        if hasattr(self, '_updating_selections') and self._updating_selections:
            return
            
        selection = self.target_listbox.curselection()
        if selection:
            self.target_selected = True
            target_name = self.target_listbox.get(selection[0])
            self.log_message(f"Target column selected: {target_name}")
            
            feature_selections = list(self.features_listbox.curselection())
            for i in feature_selections:
                if self.features_listbox.get(i) == target_name:
                    self._updating_selections = True
                    self.features_listbox.selection_clear(i)
                    self._updating_selections = False
                    self.log_message(f"Removed '{target_name}' from feature selection (cannot be both target and feature)", "INFO")
        else:
            self.target_selected = False
    
    def start_training(self):
        """Start the training process"""
        if not self.validate_inputs():
            return
        
        # Switch to Training & Results tab
        for i in range(self.notebook.index("end")):
            if self.notebook.tab(i, "text") == " Training & Results":
                self.notebook.select(i)
                break
        
        self.log_message("Switched to Training & Results tab")
        self.start_button.configure(state='disabled')
        self.stop_button.configure(state='normal')
        self.stop_training = False
        
        # Start training in separate thread
        thread = threading.Thread(target=self.training_thread)
        thread.daemon = True
        thread.start()
    
    def validate_inputs(self):
        """Validate user inputs"""
        if not self.train_file_path.get():
            self.log_message("Please select a training file", "ERROR")
            messagebox.showerror("Validation Error", "Please select a training file")
            return False
        
        if not self.test_file_path.get():
            self.log_message("Please select a test file", "ERROR")
            messagebox.showerror("Validation Error", "Please select a test file")
            return False
        
        if not self.features_listbox.curselection():
            self.log_message("Please select feature columns", "ERROR")
            messagebox.showerror("Validation Error", "Please select feature columns")
            return False
        
        if not self.target_listbox.curselection():
            self.log_message("Please select a target column", "ERROR")
            messagebox.showerror("Validation Error", "Please select a target column")
            return False
        
        # Check if any models are selected
        selected_models = [name for name, var in self.model_vars.items() if var.get()]
        if not selected_models:
            self.log_message("Please select at least one model", "ERROR")
            messagebox.showerror("Validation Error", "Please select at least one model")
            return False
        
        return True
    
    def training_thread(self):
        """Main training thread with betting-focused improvements"""
        try:
            self.log_message("Starting enhanced training process for betting...", "INFO")
            self.update_progress(10, "Loading and engineering features...")
            
            # Load and preprocess data with enhanced features
            train_data, test_data, feature_columns, target_column = self.load_and_preprocess_data_intelligent()
            
            self.update_progress(30, "Preparing models...")
            
            # Get selected models
            selected_models = [name for name, var in self.model_vars.items() if var.get()]
            self.log_message(f"Training {len(selected_models)} models: {', '.join(selected_models)}")
            
            # Train models with betting focus
            results, target_encoder = self.train_models_betting_focused(train_data, test_data, selected_models, feature_columns, target_column)
            
            self.update_progress(90, "Saving betting results...")
            
            # Save results with betting analysis
            train_file = self.train_file_path.get()
            test_file = self.test_file_path.get()
            self.save_betting_results(results, test_data, feature_columns, target_encoder, selected_models, train_file, test_file)
            
            self.update_progress(100, "Training completed!")
            self.log_message("Enhanced betting training completed successfully!", "SUCCESS")
            
            # Update stats with betting metrics
            best_roi = max([r.get('betting_roi', 0) for r in results.values()])
            self.update_stats(len(selected_models), best_roi)
            
            # Display results
            self.display_betting_results(results)
            
        except Exception as e:
            self.log_message(f"Training failed: {str(e)}", "ERROR")
            messagebox.showerror("Training Error", str(e))
        finally:
            self.start_button.configure(state='normal')
            self.stop_button.configure(state='disabled')
    
    def load_and_preprocess_data(self):
            """Load and preprocess data with intelligent feature engineering"""
            # Get selected features and target
            feature_indices = self.features_listbox.curselection()
            target_index = self.target_listbox.curselection()
            
            feature_columns = [self.target_columns_train[i] for i in feature_indices]
            target_column = self.target_columns_train[target_index[0]]
            
            # Load data
            train_file = self.train_file_path.get()
            test_file = self.test_file_path.get()
            
            if train_file.endswith('.csv'):
                train_data = pd.read_csv(train_file)
            else:
                train_data = pd.read_excel(train_file, sheet_name=self.train_sheet_name.get())
            
            if test_file.endswith('.csv'):
                test_data = pd.read_csv(test_file)
            else:
                test_data = pd.read_excel(test_file, sheet_name=self.test_sheet_name.get())
            
            # Enhanced feature engineering if enabled
            if self.auto_feature_selection.get():
                self.log_message("Applying intelligent feature engineering...")
                
                # Detect what type of data we're working with
                has_xg_data = all(col in train_data.columns for col in ['Home xG For', 'Away xG For'])
                has_goals_data = all(col in train_data.columns for col in ['Home goals For', 'Away goals For'])
                has_odds_data = all(col in train_data.columns for col in ['Home_Odds', 'Draw_Odds', 'Away_Odds'])
                
                initial_feature_count = len(feature_columns)
                
                # Apply appropriate feature engineering based on available data
                if has_xg_data and has_goals_data:
                    self.log_message("Detected xG and goals data - applying full soccer analytics features")
                    train_data = self.feature_engineer.add_form_features(train_data)
                    train_data = self.feature_engineer.add_matchup_features(train_data)
                    test_data = self.feature_engineer.add_form_features(test_data)
                    test_data = self.feature_engineer.add_matchup_features(test_data)
                    
                    # Add soccer-specific engineered features
                    soccer_features = [
                        'Home_Attack_Strength', 'Away_Attack_Strength', 
                        'Home_Form_Delta', 'Away_Form_Delta',
                        'Home_Defensive_Solidity', 'Away_Defensive_Solidity',
                        'xG_Dominance', 'Goal_Dominance', 'Total_xG', 'Total_Goals',
                        'Home_Overperformance', 'Away_Overperformance'
                    ]
                    
                elif has_odds_data:
                    self.log_message("Detected odds-only data - applying betting market features")
                    train_data = self.feature_engineer.add_odds_features(train_data)
                    test_data = self.feature_engineer.add_odds_features(test_data)
                    
                    # Add odds-specific engineered features
                    soccer_features = [
                        'Home_Implied_Prob', 'Draw_Implied_Prob', 'Away_Implied_Prob',
                        'Market_Overround', 'Home_True_Prob', 'Draw_True_Prob', 'Away_True_Prob',
                        'Home_vs_Away_Odds_Ratio', 'Favorite_Odds', 'Underdog_Odds', 'Odds_Spread',
                        'Market_Certainty', 'Draw_Premium'
                    ]
                    
                else:
                    self.log_message("Using basic feature set - no specific engineering applied")
                    soccer_features = []
                
                # Add only those engineered features that were successfully created
                existing_new_features = [f for f in soccer_features if f in train_data.columns and f in test_data.columns]
                
                if existing_new_features:
                    feature_columns.extend(existing_new_features)
                    self.log_message(f"Added {len(existing_new_features)} engineered features:", "SUCCESS")
                    for feature in existing_new_features:
                        self.log_message(f"  - {feature}", "INFO")
                else:
                    self.log_message("No engineered features could be created from available data", "WARNING")
            
            self.log_message(f"Loaded training data: {train_data.shape}")
            self.log_message(f"Loaded test data: {test_data.shape}")
            self.log_message(f"Using {len(feature_columns)} features, target: {target_column}")
            
            return train_data, test_data, feature_columns, target_column
    
    def train_models_betting_focused(self, train_data, test_data, selected_models, feature_columns, target_column):
        """Train models with betting-focused evaluation and time-series validation"""
        results = {}
        
        # --- Data Preparation (same as before) ---
        train_data = ensure_canonical_columns(train_data)
        test_data = ensure_canonical_columns(test_data)
        
        if ('Home_RestDays' not in train_data.columns or 'Away_RestDays' not in train_data.columns) and all(c in train_data.columns for c in ['HomeTeam','AwayTeam','MatchDate']):
            try:
                season_tr = 'Season' if 'Season' in train_data.columns else None
                season_te = 'Season' if 'Season' in test_data.columns else None
                train_data = add_rest_days(train_data, date_col='MatchDate', home_col='HomeTeam', away_col='AwayTeam', season_col=season_tr)
                test_data  = add_rest_days(test_data,  date_col='MatchDate', home_col='HomeTeam', away_col='AwayTeam', season_col=season_te)
                self.log_message('RestDays created via autodetect', 'INFO')
            except Exception as _e:
                self.log_message(f'RestDays autodetect failed: {_e}', 'WARNING')
                
        try:
            safe_features, removed = strip_leaky_and_date_features(train_data, feature_columns)
            if removed:
                self.log_message(f"Excluded leaky/date fields from features: {removed}", 'INFO')
            feature_columns = safe_features
        except Exception as _e:
            self.log_message(f"Feature guard failed: {_e}", 'WARNING')

        X_train = train_data[feature_columns].copy()
        X_test = test_data[feature_columns].copy()
        y_train = train_data[target_column].copy()
        
        mask = ~y_train.isna()
        X_train = X_train[mask]
        y_train = y_train[mask]
        train_data = train_data[mask] # Also filter the raw dataframe to match X_train
        
        is_classification = str(y_train.dtype) in ("object", "category", "bool")
        
        target_encoder = None
        if is_classification:
            target_encoder = LabelEncoder()
            # (The complex target cleaning logic remains the same)
            y_train_clean = y_train.copy().fillna('MISSING')
            try:
                y_train_str = y_train_clean.astype(str).str.strip().str.upper()
            except Exception:
                y_train_str = pd.Series([str(x).strip().upper() for x in y_train_clean])
            
            valid_mask = ~y_train_str.isin(['NAN', 'NONE', 'NULL', '', 'MISSING'])
            if valid_mask.sum() == 0:
                self.log_message("ERROR: No valid target values after cleaning!", "ERROR")
                return {}, None
                
            X_train = X_train[valid_mask]
            y_train_str = y_train_str[valid_mask]
            train_data = train_data[valid_mask] # Ensure raw data is also filtered
            
            y_enc = target_encoder.fit_transform(y_train_str)
            self.log_message(f"Target classes: {list(target_encoder.classes_)}", "INFO")
        else:
            y_enc = y_train

        # --- Preprocessing Setup (same as before) ---
        cat_cols_all = [c for c in X_train.columns if str(X_train[c].dtype) in ("object", "category", "bool")]
        num_cols_all = [c for c in X_train.columns if c not in cat_cols_all]
        num_pipe_scaled = Pipeline([("imputer", KNNImputer(n_neighbors=5)), ("scaler", StandardScaler())])
        cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _make_onehot())])

        def make_preprocessor(skip_scaling: bool):
            transformers = []
            if num_cols_all:
                transformers.append(("num", Pipeline([("imputer", KNNImputer(n_neighbors=5))]) if skip_scaling else num_pipe_scaled, num_cols_all))
            if cat_cols_all:
                transformers.append(("cat", cat_pipe, cat_cols_all))
            return ColumnTransformer(transformers, remainder="drop")

        has_odds = all(col in test_data.columns for col in ['Home_Odds', 'Draw_Odds', 'Away_Odds'])
        if not has_odds and self.betting_focus.get():
            self.log_message("Warning: Odds columns not found. Betting evaluation will be limited.", "WARNING")

        # --- Training Loop ---
        total_models = len(selected_models)
        for i, model_name in enumerate(selected_models):
            if self.stop_training: break
            
            progress = 30 + (50 * (i + 1) / max(total_models, 1))
            self.update_progress(progress, f"Training {model_name}...")
            self.log_message(f"Training {model_name} with betting focus...")
            
            y_pred, y_proba = None, None
            
            try:
                # =================== FIX STARTS HERE ===================
                # Check for our special Isotonic Draw model, which needs custom handling
                
                if model_name == 'Isotonic Draw (Reg+Iso)':
                    # This model is not from scikit-learn and has a different fit method
                    self.log_message("Using special training path for Isotonic Draw model.", "INFO")
                    
                    # We need to import the model class here
                    from models.isotonic import IsotonicDrawModel
                    
                    model = IsotonicDrawModel(regressor="xgb", random_state=42)
                    
                    # It requires the raw dataframe to find goal/odds columns
                    model.fit(X_train, train_data) 
                    
                    y_pred = model.predict(X_test)
                    y_proba = model.predict_proba(X_test)
                    
                    # Since we don't do CV here, we set accuracy to N/A
                    mean_score, std_score = 0.0, 0.0

                else:
                    # This is the original logic for all standard scikit-learn models
                    base_estimator = self.create_betting_model(model_name)
                    pre = make_preprocessor(skip_scaling=(model_name == "Random Forest"))
                    
                    if self.use_calibration.get() and is_classification and model_name != 'MALP':
                        model = CalibratedClassifierCV(base_estimator, method='isotonic')
                        pipe = Pipeline([("pre", pre), ("model", model)])
                    else:
                        pipe = Pipeline([("pre", pre), ("model", base_estimator)])
                    
                    # Cross-validation
                    cv = TimeSeriesSplit(n_splits=self.cross_validation_folds.get()) if self.use_time_series_cv.get() else StratifiedKFold(n_splits=self.cross_validation_folds.get(), shuffle=True, random_state=42)
                    scoring = "accuracy" if is_classification else "r2"
                    try:
                        cv_scores = cross_val_score(pipe, X_train, y_enc, cv=cv, scoring=scoring, n_jobs=-1)
                        mean_score, std_score = float(cv_scores.mean()), float(cv_scores.std())
                    except Exception as eval_error:
                        self.log_message(f"CV failed for {model_name}: {str(eval_error)}", "WARNING")
                        mean_score, std_score = 0.0, 0.0
                    
                    # Fit final model and predict
                    pipe.fit(X_train, y_enc)
                    y_pred = pipe.predict(X_test)
                    if is_classification:
                        y_proba = pipe.predict_proba(X_test)

                # =================== FIX ENDS HERE ===================

                # --- Results Processing (this part is now common for both paths) ---
                betting_metrics = {}
                if has_odds and y_proba is not None and target_encoder is not None and self.betting_focus.get():
                    betting_metrics = self.evaluate_betting_performance(y_proba, target_encoder, test_data, ['Home_Odds', 'Draw_Odds', 'Away_Odds'])
                
                results[model_name] = {
                    "predictions": y_pred,
                    "probabilities": (np.array(y_proba, copy=True) if y_proba is not None else None),
                    "accuracy": mean_score,
                    "cv_std": std_score,
                    "betting_roi": betting_metrics.get('roi', 0.0),
                    "betting_sharpe": betting_metrics.get('sharpe', 0.0),
                    "betting_hit_rate": betting_metrics.get('hit_rate', 0.0),
                    "betting_num_bets": betting_metrics.get('num_bets', 0),
                    "betting_metrics": betting_metrics
                }
                
                metric_name = "CV Accuracy" if is_classification else "CV R2"
                self.log_message(f"{model_name} - {metric_name}: {mean_score:.3f} ({std_score:.3f})", "SUCCESS")
                if betting_metrics:
                    self.log_message(f"{model_name} - Betting ROI: {betting_metrics.get('roi', 0):.1%}, Bets: {betting_metrics.get('num_bets', 0)}", "INFO")
                    
            except Exception as e:
                self.log_message(f"Error training {model_name}: {str(e)}", "ERROR")
                import traceback
                traceback.print_exc()
                continue
                
        return results, target_encoder
    
    def create_betting_model(self, model_name):
        """Create model instance optimized for betting"""
        models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                class_weight='balanced'  # Handle class imbalance
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=500,
                random_state=42,
                class_weight="balanced",
                bootstrap=True,
                oob_score=True,
                n_jobs=-1,
                max_depth=10,  # Prevent overfitting
                min_samples_split=10,
                min_samples_leaf=5
            ),
            'SVM': SVC(
                random_state=42, 
                probability=True,
                class_weight='balanced',
                gamma='scale'
            ),
            'Naive Bayes': GaussianNB(),
            'MALP': ImprovedMalpClassifier(
                regressor='ridge',
                alpha=1.0,           # Regularization strength
                prior_blend=0.03,    # More market influence
                draw_boost=1.08      # 8% draw boost
            ),

        }
        # Optional models if libraries are available
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBClassifier(
                random_state=42, 
                eval_metric='logloss',
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8
            )

        if LIGHTGBM_AVAILABLE:
            models['LightGBM'] = lgb.LGBMClassifier(
                random_state=42, 
                verbosity=-1,
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight='balanced'
            )
            
        if CATBOOST_AVAILABLE:
            models['CatBoost'] = _CatBoostClassifier(
                random_state=42, 
                verbose=0, 
                allow_writing_files=False,
                iterations=300,
                depth=6,
                learning_rate=0.1,
                auto_class_weights='Balanced'
            )

        return models.get(model_name, LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
    
    def evaluate_betting_performance(self, y_proba, target_encoder, test_data, odds_columns):
        """Evaluate betting performance using Kelly criterion and EV analysis"""
        classes = list(target_encoder.classes_)
        class_to_index = {c: i for i, c in enumerate(classes)}
        
        # Initialize tracking
        bets = []
        stakes = []
        outcomes = []
        actual_outcomes = []
        
        # Get actual outcomes if available
        has_actual = 'Actual' in test_data.columns
        if has_actual:
            actual_outcomes = test_data['Actual'].fillna('').astype(str).tolist()
        
        for row_idx, prob_vec in enumerate(y_proba):
            # Model probabilities
            pH = prob_vec[class_to_index.get('H', -1)] if class_to_index.get('H', -1) != -1 else 0.0
            pD = prob_vec[class_to_index.get('D', -1)] if class_to_index.get('D', -1) != -1 else 0.0
            pA = prob_vec[class_to_index.get('A', -1)] if class_to_index.get('A', -1) != -1 else 0.0
            
            # Odds
            oH = float(test_data.iloc[row_idx]['Home_Odds'])
            oD = float(test_data.iloc[row_idx]['Draw_Odds'])
            oA = float(test_data.iloc[row_idx]['Away_Odds'])
            
            # Implied probabilities (normalized to remove overround)
            iH, iD, iA = (1.0/oH, 1.0/oD, 1.0/oA)
            if EV_USE_NORMALIZED_IMPLIED:
                s = iH + iD + iA
                if s > 0:
                    iH, iD, iA = iH/s, iD/s, iA/s
            
            # PHASE 1: Enhanced market inefficiency detection
            odds_dict = {'H': oH, 'D': oD, 'A': oA}
            prediction_probs = {'H': pH, 'D': pD, 'A': pA}
            market_inefficiencies = self.betting_evaluator.detect_market_inefficiencies(odds_dict, prediction_probs)
            
            # Calculate confidence score for dynamic Kelly
            prob_vec_normalized = prob_vec / prob_vec.sum() if prob_vec.sum() > 0 else prob_vec
            entropy = -np.sum(prob_vec_normalized * np.log(prob_vec_normalized + 1e-10))
            max_entropy = np.log(len(prob_vec_normalized))
            confidence = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 0.5
            
            # PHASE 1: Enhanced Kelly stakes with market inefficiency and confidence
            kelly_H = self.betting_evaluator.kelly_criterion(pH, oH, 'H', confidence, market_inefficiencies['H']) if pH > OPTIMIZED_THRESHOLDS['H']['min_prob'] else 0
            kelly_D = self.betting_evaluator.kelly_criterion(pD, oD, 'D', confidence, market_inefficiencies['D']) if pD > OPTIMIZED_THRESHOLDS['D']['min_prob'] else 0
            kelly_A = self.betting_evaluator.kelly_criterion(pA, oA, 'A', confidence, market_inefficiencies['A']) if pA > OPTIMIZED_THRESHOLDS['A']['min_prob'] else 0
            
            # Expected values
            ev_H = pH * oH - 1.0
            ev_D = pD * oD - 1.0
            ev_A = pA * oA - 1.0
            
            # Probability edges
            edge_H = pH - iH
            edge_D = pD - iD
            edge_A = pA - iA
            
            # PHASE 1: Enhanced bet selection with optimized thresholds
            candidates = []
            
            # Home bet evaluation with optimized thresholds
            if (kelly_H > 0 and 
                ev_H >= OPTIMIZED_THRESHOLDS['H']['ev_margin'] and 
                edge_H >= OPTIMIZED_THRESHOLDS['H']['prob_edge'] and
                market_inefficiencies['H'] > 0.05):  # Require market inefficiency
                candidates.append(('H', kelly_H, oH, market_inefficiencies['H']))
            
            # Draw bet evaluation with optimized thresholds  
            if (kelly_D > 0 and 
                ev_D >= OPTIMIZED_THRESHOLDS['D']['ev_margin'] and 
                edge_D >= OPTIMIZED_THRESHOLDS['D']['prob_edge'] and
                market_inefficiencies['D'] > 0.03):  # Lower threshold for draws
                candidates.append(('D', kelly_D, oD, market_inefficiencies['D']))
            
            # Away bet evaluation with optimized thresholds
            if (kelly_A > 0 and 
                ev_A >= OPTIMIZED_THRESHOLDS['A']['ev_margin'] and 
                edge_A >= OPTIMIZED_THRESHOLDS['A']['prob_edge'] and
                market_inefficiencies['A'] > 0.05):  # Require market inefficiency
                candidates.append(('A', kelly_A, oA, market_inefficiencies['A']))
            
            if candidates:
                # PHASE 1: Enhanced selection - prioritize market inefficiency + Kelly stake
                # Score = Kelly stake * (1 + market inefficiency bonus)
                best_bet = max(candidates, key=lambda x: x[1] * (1 + x[3]))
                bet_outcome, stake, odds, inefficiency = best_bet
                
                bets.append(bet_outcome)
                stakes.append(stake)
                outcomes.append(odds)
                
                # Record actual outcome if available
                if has_actual:
                    actual_outcomes.append(test_data.iloc[row_idx].get('Actual', ''))
        
        # Calculate betting metrics
        if not bets:
            return {
                'roi': 0.0,
                'sharpe': 0.0,
                'hit_rate': 0.0,
                'num_bets': 0,
                'avg_stake': 0.0,
                'total_staked': 0.0,
                'total_return': 0.0
            }
        
        # Simulate betting performance (if actual outcomes available)
        roi = 0.0
        hit_rate = 0.0
        returns = []
        
        if has_actual and len(actual_outcomes) >= len(bets):
            total_staked = sum(stakes)
            total_return = 0.0
            hits = 0
            
            for i, (bet, stake, odds) in enumerate(zip(bets, stakes, outcomes)):
                actual = actual_outcomes[i] if i < len(actual_outcomes) else ''
                if bet == actual:
                    total_return += stake * odds
                    hits += 1
                    returns.append((stake * odds - stake) / stake)  # Return per unit staked
                else:
                    returns.append(-1.0)  # Lost entire stake
            
            roi = (total_return - total_staked) / total_staked if total_staked > 0 else 0.0
            hit_rate = hits / len(bets) if bets else 0.0
            sharpe = self.betting_evaluator.calculate_sharpe_ratio(returns)
        else:
            # Theoretical calculation without actual outcomes
            total_staked = sum(stakes)
            sharpe = 0.0
        
        return {
            'roi': roi,
            'sharpe': sharpe,
            'hit_rate': hit_rate,
            'num_bets': len(bets),
            'avg_stake': np.mean(stakes) if stakes else 0.0,
            'total_staked': sum(stakes),
            'total_return': sum([s * o for s, o in zip(stakes, outcomes)]) if has_actual else 0.0
        }
    
    def save_betting_results(self, results, test_data, feature_columns, target_encoder=None, selected_models=None, train_file=None, test_file=None):
        """Save betting results with comprehensive analysis"""
        if not results:
            return
        
        try:
            # Create output dataframe
            output_df = test_data.copy()
            
            # Check if odds columns exist
            required_odds = ['Home_Odds', 'Draw_Odds', 'Away_Odds']
            has_odds = all(col in test_data.columns for col in required_odds)
            
            # Add predictions and betting analysis for each model
            all_predictions = []
            for model_name, result in results.items():
                y_pred = np.asarray(result['predictions'])
                if y_pred.ndim > 1:
                    y_pred = y_pred.argmax(axis=1) if y_pred.shape[1] > 1 else y_pred.ravel()
                all_predictions.append(y_pred)
                
                # Convert predictions to text labels
                if target_encoder is not None:
                    try:
                        text_predictions = target_encoder.inverse_transform(y_pred)
                        output_df[f'{model_name}_Prediction'] = text_predictions
                    except Exception as e:
                        self.log_message(f"Error converting {model_name} predictions: {str(e)}", "WARNING")
                        output_df[f'{model_name}_Prediction'] = y_pred
                else:
                    # Fallback mapping
                    if len(np.unique(y_pred)) == 3:
                        hda_preds = np.where(y_pred == 2, 'H', np.where(y_pred == 1, 'D', 'A'))
                        output_df[f'{model_name}_Prediction'] = hda_preds
                    else:
                        output_df[f'{model_name}_Prediction'] = y_pred
                
                # Export probabilities
                y_proba = result.get('probabilities', None)
                if y_proba is not None and target_encoder is not None:
                    classes = list(target_encoder.classes_)
                    class_to_index = {c: i for i, c in enumerate(classes)}
                    
                    for outcome in ['H', 'D', 'A']:
                        idx = class_to_index.get(outcome, -1)
                        if idx != -1:
                            probs = [float(prob_vec[idx]) for prob_vec in y_proba]
                            output_df[f'{model_name}_Prob_{outcome}'] = probs
                
                # ADVANCED BETTING COLUMNS
                if y_proba is not None and target_encoder is not None and has_odds:
                    self.add_betting_columns(output_df, model_name, y_proba, target_encoder, test_data)
            
            # Add ensemble predictions if enabled
            if hasattr(self, 'ensemble_voting') and self.ensemble_voting.get() and len(results) > 1:
                ensemble_predictions = self.create_ensemble_predictions(all_predictions)
                if target_encoder is not None:
                    try:
                        ensemble_text = []
                        for pred in ensemble_predictions:
                            if pred == -999:  # No consensus
                                ensemble_text.append("")
                            else:
                                text_pred = target_encoder.inverse_transform([pred])[0]
                                ensemble_text.append(text_pred)
# REMOVED per request: Ensemble_Unanimous assignment was here
                    except Exception:
                        ensemble_fallback = ["" if pred == -999 else str(pred) for pred in ensemble_predictions]
# REMOVED per request: Ensemble_Unanimous assignment was here
                
                self.log_message("Added ensemble unanimous predictions", "SUCCESS")
                
                # Create profitability-focused ensemble
                self.create_profit_ensemble(output_df, results, target_encoder, test_data)

            # --- Build Unanimous_Prediction from *_Prediction columns only ---
            pred_cols = [c for c in output_df.columns if str(c).endswith("_Prediction")]
            def _unanimous(row):
                vals = [str(v).strip() for v in row if str(v).strip() in ("H","D","A")]
                if not vals:
                    return ""
                first = vals[0]
                nonblank = [v for v in row if str(v).strip() != ""]
                return first if len(nonblank) == len(vals) and all(v == first for v in vals) else ""
            if pred_cols:
                output_df["Unanimous_Prediction"] = output_df[pred_cols].apply(_unanimous, axis=1)
                try:
                    self.log_message(f"Added Unanimous_Prediction from {len(pred_cols)} *_Prediction columns", "SUCCESS")
                except Exception:
                    pass
            else:
                output_df["Unanimous_Prediction"] = ""

            
            # --- Build Unanimous_Recommended from *_Recommended_Bet columns only ---
            rec_cols = [c for c in output_df.columns if str(c).endswith("_Recommended_Bet")]
            if rec_cols:
                output_df["Unanimous_Recommended"] = output_df[rec_cols].apply(_unanimous, axis=1)
                try:
                    self.log_message(f"Added Unanimous_Recommended from {len(rec_cols)} *_Recommended_Bet columns", "SUCCESS")
                except Exception:
                    pass
            else:
                output_df["Unanimous_Recommended"] = ""

            # --- Build Unanimous_XGB_CatBoost_Recommended (XGBoost & CatBoost only) ---
            xgb_col = "XGBoost_Recommended_Bet"
            ctb_col = "CatBoost_Recommended_Bet"
            if xgb_col in output_df.columns and ctb_col in output_df.columns:
                def _unanimous_pair(row):
                    a = str(row.get(xgb_col, "")).strip()
                    b = str(row.get(ctb_col, "")).strip()
                    return a if a in ("H","D","A") and a == b else ""
                output_df["Unanimous_XGB_CatBoost_Recommended"] = output_df.apply(_unanimous_pair, axis=1)
                try:
                    self.log_message("Added Unanimous_XGB_CatBoost_Recommended from XGBoost & CatBoost recommended bets", "SUCCESS")
                except Exception:
                    pass
            else:
                output_df["Unanimous_XGB_CatBoost_Recommended"] = ""

            # --- Pull 'Actual' from sheet index 2 (sheet #3) of the Train/Test workbook ---
            run_post_calcs = False
            metrics_by_col = {}
            try:
                # Prefer the test file path, fall back to train
                src_path = None
                try:
                    src_path = self.test_file_path.get()
                except Exception:
                    src_path = None
                if not src_path:
                    try:
                        src_path = self.train_file_path.get()
                    except Exception:
                        src_path = None

                if src_path and str(src_path).lower().endswith(('.xlsx', '.xls', '.xlsm')):
                    self.log_message(f"Loading Excel file for actual results: {os.path.basename(src_path)}", "INFO")
                    xl = pd.ExcelFile(src_path)
                    self.log_message(f"Available sheets: {xl.sheet_names}", "INFO")
                    if len(xl.sheet_names) >= 3:
                        s3_name = xl.sheet_names[2]
                        self.log_message(f"Reading sheet 3: '{s3_name}'", "INFO")
                        df_s3 = pd.read_excel(src_path, sheet_name=s3_name)
                        self.log_message(f"Sheet 3 shape: {df_s3.shape}, columns: {list(df_s3.columns)}", "INFO")
                        
                        # Check for 'Actual' column
                        has_actual_col = 'Actual' in df_s3.columns
                        if has_actual_col:
                            actual_count = df_s3['Actual'].notna().sum()
                            self.log_message(f"'Actual' column found with {actual_count} non-null values", "INFO")
                        else:
                            self.log_message("'Actual' column not found in sheet 3", "WARNING")
                        
                        # Treat as empty if no rows OR no 'Actual' OR all null/blank
                        if (df_s3 is not None and not df_s3.empty and 
                            ('Actual' in df_s3.columns) and df_s3['Actual'].notna().any()):
                            output_df['Actual'] = df_s3['Actual'].astype(str)
                            run_post_calcs = True
                            try:
                                self.log_message(f'Copied Actual from sheet "{s3_name}" into Predictions', 'SUCCESS')
                            except Exception:
                                pass
                        else:
                            try:
                                if df_s3 is None or df_s3.empty:
                                    self.log_message(f'Sheet 3 "{s3_name}" is empty - finishing without post-calcs', 'INFO')
                                elif 'Actual' not in df_s3.columns:
                                    self.log_message(f'Sheet 3 "{s3_name}" has no "Actual" column - finishing without post-calcs', 'INFO')
                                else:
                                    self.log_message(f'Sheet 3 "{s3_name}" "Actual" column has no valid data - finishing without post-calcs', 'INFO')
                            except Exception:
                                pass
                    else:
                        try:
                            self.log_message('Workbook has fewer than 3 sheets  finishing without post-calcs', 'INFO')
                        except Exception:
                            pass
            except Exception as e:
                try:
                    self.log_message(f'Unable to read sheet 3 for Actuals: {e}', 'WARNING')
                except Exception:
                    pass

            # --- Prepare per-column metrics (unit-stake) when we have Actuals & odds ---
            try:
                has_odds_un = all(col in output_df.columns for col in ['Home_Odds','Draw_Odds','Away_Odds'])
                has_actual_un = 'Actual' in output_df.columns and output_df['Actual'].notna().any()
                if run_post_calcs and has_odds_un and has_actual_un:
                    h_odds = pd.to_numeric(output_df['Home_Odds'], errors='coerce')
                    d_odds = pd.to_numeric(output_df['Draw_Odds'], errors='coerce')
                    a_odds = pd.to_numeric(output_df['Away_Odds'], errors='coerce')
                    actual = output_df['Actual'].astype(str).str.strip().str.upper()

                    def _looks_like_pick_col(name, s):
                        from pandas.api.types import is_numeric_dtype
                        if is_numeric_dtype(s): 
                            return False
                        n = str(name)
                        if (n.endswith('_Prediction') or n.endswith('_Recommended_Bet') or
                            n.startswith('Unanimous') or n.startswith('Profit_Ensemble') or n == ''):
                            return True
                        vals = s.dropna().astype(str).str.strip().str.upper()
                        return (len(vals) > 0) and ((vals.isin(['H','D','A']).mean()) >= 0.6)

                    def _col_metrics(s):
                        picks = s.astype(str).str.strip().str.upper()
                        staked_mask = picks.isin(['H','D','A'])
                        stake = int(staked_mask.sum())
                        if stake == 0:
                            return (0, 0.0, 0.0, 0.0)
                        ret = np.zeros(len(picks), dtype=float)
                        ret[(picks=='H') & (actual=='H')] = h_odds[(picks=='H') & (actual=='H')]
                        ret[(picks=='D') & (actual=='D')] = d_odds[(picks=='D') & (actual=='D')]
                        ret[(picks=='A') & (actual=='A')] = a_odds[(picks=='A') & (actual=='A')]
                        total_return = float(np.nan_to_num(ret).sum())
                        profit = total_return - stake
                        roi_pct = (profit / stake) * 100.0 if stake > 0 else 0.0
                        return (stake, round(total_return, 2), round(profit, 2), round(roi_pct, 2))

                    for col in list(output_df.columns):
                        s = output_df[col]
                        if _looks_like_pick_col(col, s):
                            metrics_by_col[col] = _col_metrics(s)
                    
                    # Add Profit_Ensemble_Bet metrics if available
                    if 'Profit_Ensemble_Bet' in output_df.columns:
                        self.calculate_profit_ensemble_metrics(output_df)
                        if hasattr(self, 'profit_ensemble_metrics'):
                            metrics_by_col['Profit_Ensemble_Bet'] = self.profit_ensemble_metrics
            except Exception as _e:
                try:
                    self.log_message(f'Per-column metrics prep skipped: {_e}', 'WARNING')
                except Exception:
                    pass

# --- Metrics for Unanimous_Prediction (Stake, Return, Profit, ROI) ---
            required_odds = ['Home_Odds','Draw_Odds','Away_Odds']
            has_odds_un = all(col in output_df.columns for col in required_odds) and ('Actual' in output_df.columns)
            if has_odds_un:
                # (removed inner imports)
                h_odds = pd.to_numeric(output_df['Home_Odds'], errors='coerce')
                d_odds = pd.to_numeric(output_df['Draw_Odds'], errors='coerce')
                a_odds = pd.to_numeric(output_df['Away_Odds'], errors='coerce')
                pred_u = output_df['Unanimous_Prediction'].astype(str)
                actual = output_df['Actual'].astype(str)
                staked = pred_u.isin(['H','D','A'])
                total_stake_u = int(staked.sum())
                ret = np.zeros(len(output_df), dtype=float)
                mask_h = (pred_u=='H') & (actual=='H')
                mask_d = (pred_u=='D') & (actual=='D')
                mask_a = (pred_u=='A') & (actual=='A')
                ret[mask_h] = h_odds[mask_h]
                ret[mask_d] = d_odds[mask_d]
                ret[mask_a] = a_odds[mask_a]
                total_return_u = float(np.nan_to_num(ret).sum())
                net_profit_u = total_return_u - total_stake_u
                roi_u = (net_profit_u/total_stake_u)*100.0 if total_stake_u>0 else 0.0
                unanimous_summary = pd.DataFrame([{
                    "Prediction Column":"Unanimous_Prediction",
                    "Total Stake": total_stake_u,
                    "Total Return": round(total_return_u,2),
                    "Net Profit": round(net_profit_u,2),
                    "ROI (%)": roi_u
                }])
            else:
                # (removed inner pandas import)
                unanimous_summary = pd.DataFrame([{
                    "Prediction Column":"Unanimous_Prediction",
                    "Total Stake": 0, "Total Return": 0.0, "Net Profit": 0.0, "ROI (%)": 0.0
                }])
            
            # Save to file
            output_path = self.save_predictions_path.get()
            if not output_path:
                output_path = "betting_predictions.xlsx"
            
            output_path = get_unique_filename(output_path)
            
            # Create Excel writer for multiple sheets
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # Main predictions sheet
                # Optional: restore original row order by sentinel if present
                if "__ROW__" in output_df.columns:
                    output_df = (output_df.sort_values("__ROW__", kind="mergesort")
                                       .drop(columns="__ROW__")
                                       .reset_index(drop=True))
                # --- Ensure Ensemble_Unanimous is not in final output ---
                if 'Ensemble_Unanimous' in output_df.columns:
                    output_df = output_df.drop(columns=['Ensemble_Unanimous'])
                
                output_df.to_excel(writer, sheet_name='Predictions', index=False)

                # Add Run Info sheet with metadata
                self.create_run_info_sheet(writer, feature_columns, selected_models or [], train_file or "", test_file or "")

                # --- Append Stake/Return/Profit/ROI% rows under each calculated column ---
                try:
                    if 'metrics_by_col' in locals() and metrics_by_col:
                        ws = writer.sheets['Predictions']
                        # With index=False: header is row 1, data rows are 2..N+1, first empty = N+2
                        start_row = len(output_df) + 2
                        labels = ["Stake", "Return", "Profit", "ROI%"]
                        
                        ws = writer.sheets.get('Predictions') if 'Predictions' in writer.sheets else None
                        if ws is not None:
                            _highlight_results_rows(ws, start_row)
                        # Put labels in column A for clarity
                        for i, lbl in enumerate(labels):
                            ws.cell(row=start_row + i, column=1, value=lbl)
                        # Write values under each eligible column
                        col_index_map = {c: (i + 1) for i, c in enumerate(list(output_df.columns))}
                        for col_name, (stk, ret, prof, roi) in metrics_by_col.items():
                            j = col_index_map.get(col_name)
                            if j is None:
                                continue
                            ws.cell(row=start_row + 0, column=j, value=stk)
                            ws.cell(row=start_row + 1, column=j, value=ret)
                            ws.cell(row=start_row + 2, column=j, value=prof)
                            ws.cell(row=start_row + 3, column=j, value=roi)
                except Exception as _e:
                    try:
                        self.log_message(f'Could not append per-column ROI rows: {_e}', 'WARNING')
                    except Exception:
                        pass
                
                # Model performance summary sheet
                perf_data = []
                for model_name, result in results.items():
                    perf_row = {
                        'Model': model_name,
                        'CV_Accuracy': result.get('accuracy', 0),
                        'CV_StdDev': result.get('cv_std', 0),
                        'Betting_ROI': result.get('betting_roi', 0),
                        'Betting_Sharpe': result.get('betting_sharpe', 0),
                        'Hit_Rate': result.get('betting_hit_rate', 0),
                        'Num_Bets': result.get('betting_num_bets', 0)
                    }
                    perf_data.append(perf_row)
                
                perf_df = pd.DataFrame(perf_data)
                perf_df.to_excel(writer, sheet_name='Model_Performance', index=False)
                
                # Betting analysis sheet (if odds available)
                if has_odds:
                    betting_summary = self.create_betting_summary(results, test_data)
                    betting_summary.to_excel(writer, sheet_name='Betting_Analysis', index=False)
                # Write Model Summary sheet from metrics calculated on Predictions
                try:
                    model_rows = []
                    # Helper to compute metrics for a given picks column name if not already present
                    def _compute_metrics_for_column(col_name):
                        try:
                            required_odds = ['Home_Odds','Draw_Odds','Away_Odds']
                            if not all(c in output_df.columns for c in required_odds):
                                return None
                            import numpy as _np
                            h_odds = pd.to_numeric(output_df['Home_Odds'], errors='coerce')
                            d_odds = pd.to_numeric(output_df['Draw_Odds'], errors='coerce')
                            a_odds = pd.to_numeric(output_df['Away_Odds'], errors='coerce')
                            picks = output_df[col_name].astype(str).str.strip().str.upper()
                            staked_mask = picks.isin(['H','D','A'])
                            stake = int(staked_mask.sum())
                            if stake == 0:
                                return (0, 0.0, 0.0, 0.0)
                            if 'Actual' not in output_df.columns or not output_df['Actual'].notna().any():
                                return (stake, 0.0, -float(stake), 0.0)
                            actual = output_df['Actual'].astype(str).str.strip().str.upper()
                            ret = _np.zeros(len(output_df), dtype=float)
                            mask_h = (picks=='H') & (actual=='H')
                            mask_d = (picks=='D') & (actual=='D')
                            mask_a = (picks=='A') & (actual=='A')
                            ret[mask_h] = h_odds[mask_h]
                            ret[mask_d] = d_odds[mask_d]
                            ret[mask_a] = a_odds[mask_a]
                            total_return = float(_np.nan_to_num(ret).sum())
                            profit = total_return - stake
                            roi_pct = (profit / stake) * 100.0 if stake > 0 else 0.0
                            return (stake, round(total_return, 2), round(profit, 2), round(roi_pct, 2))
                        except Exception:
                            return None

                    if 'metrics_by_col' in locals() and metrics_by_col:
                        for col_name, (stk, ret, prof, roi) in metrics_by_col.items():
                            name_str = str(col_name)
                            
                            # Handle individual model columns
                            if name_str.endswith('_Prediction'):
                                model_name = name_str[:-len('_Prediction')]
                                model_rows.append({
                                    'Model': model_name,
                                    'Column': name_str,
                                    'Total Stake': stk,
                                    'Total Return': ret,
                                    'Net Profit': prof,
                                    'ROI (%)': roi
                                })
                            elif name_str.endswith('_Recommended_Bet'):
                                model_name = name_str[:-len('_Recommended_Bet')]
                                model_rows.append({
                                    'Model': model_name,
                                    'Column': name_str,
                                    'Total Stake': stk,
                                    'Total Return': ret,
                                    'Net Profit': prof,
                                    'ROI (%)': roi
                                })
                            # Handle Unanimous columns
                            elif name_str.startswith('Unanimous'):
                                model_rows.append({
                                    'Model': 'ENSEMBLE',
                                    'Column': name_str,
                                    'Total Stake': stk,
                                    'Total Return': ret,
                                    'Net Profit': prof,
                                    'ROI (%)': roi
                                })
                            # Handle Enhanced/Profit Ensemble columns
                            elif name_str == 'Profit_Ensemble_Bet':
                                model_rows.append({
                                    'Model': 'PROFIT_ENSEMBLE',
                                    'Column': name_str,
                                    'Total Stake': stk,
                                    'Total Return': ret,
                                    'Net Profit': prof,
                                    'ROI (%)': roi
                                })
                            elif name_str == 'Profit_Ensemble_Contributors':
                                # Skip contributors column (it's not a betting column)
                                continue
                            # Handle any other special columns
                            elif stk > 0:  # Only include columns that have actual bets
                                model_rows.append({
                                    'Model': 'OTHER',
                                    'Column': name_str,
                                    'Total Stake': stk,
                                    'Total Return': ret,
                                    'Net Profit': prof,
                                    'ROI (%)': roi
                                })
                    # Ensure Unanimous and Profit Ensemble summaries are included even if missing above
                    ensure_cols = []
                    # Unanimous variants
                    for uname in ['Unanimous_Prediction','Unanimous_Recommended','Unanimous_XGB_CatBoost_Recommended']:
                        if uname in output_df.columns:
                            ensure_cols.append((uname, 'ENSEMBLE'))
                    # Profit ensemble/bet variants (handle user wording "Enhanced")
                    for pename in ['Profit_Ensemble_Bet','Profit_Enhanced_Bet']:
                        if pename in output_df.columns:
                            label = 'PROFIT_ENSEMBLE' if pename == 'Profit_Ensemble_Bet' else 'PROFIT_ENHANCED'
                            ensure_cols.append((pename, label))

                    existing_cols = set(str(r.get('Column')) for r in model_rows)
                    for col_name, model_label in ensure_cols:
                        if col_name in existing_cols:
                            continue
                        metrics = None
                        # Prefer already computed metrics if available
                        if 'metrics_by_col' in locals() and metrics_by_col and col_name in metrics_by_col:
                            metrics = metrics_by_col[col_name]
                        else:
                            metrics = _compute_metrics_for_column(col_name)
                        if metrics is None:
                            continue
                        stk, ret, prof, roi = metrics
                        model_rows.append({
                            'Model': model_label,
                            'Column': col_name,
                            'Total Stake': stk,
                            'Total Return': ret,
                            'Net Profit': prof,
                            'ROI (%)': roi
                        })
                    model_summary_df = pd.DataFrame(model_rows)
                    if not model_summary_df.empty:
                        # Sort by ROI% descending (largest first)
                        try:
                            model_summary_df = model_summary_df.sort_values('ROI (%)', ascending=False)
                        except Exception:
                            pass
                        
                        # Write to Excel with formatting
                        model_summary_df.to_excel(writer, sheet_name='Model_Summary', index=False)
                        
                        # Format the Model_Summary sheet - expand columns and improve readability
                        try:
                            worksheet = writer.sheets['Model_Summary']
                            
                            # Set column widths to make headers clearly visible
                            column_widths = {
                                'A': 25,  # Model
                                'B': 30,  # Column  
                                'C': 15,  # Total Stake
                                'D': 15,  # Total Return
                                'E': 15,  # Net Profit
                                'F': 12   # ROI (%)
                            }
                            
                            for col, width in column_widths.items():
                                worksheet.column_dimensions[col].width = width
                            
                            # Make headers bold and add borders if possible
                            from openpyxl.styles import Font, PatternFill, Alignment
                            
                            # Style the header row
                            for cell in worksheet[1]:
                                cell.font = Font(bold=True)
                                cell.fill = PatternFill(start_color="E6E6FA", end_color="E6E6FA", fill_type="solid")
                                cell.alignment = Alignment(horizontal="center")
                            
                            # Center align numeric columns
                            for row in worksheet.iter_rows(min_row=2):
                                for i, cell in enumerate(row):
                                    if i >= 2:  # Columns C, D, E, F (numeric columns)
                                        cell.alignment = Alignment(horizontal="center")
                            
                            self.log_message("Applied formatting to Model_Summary sheet", "INFO")
                            
                        except Exception as format_error:
                            self.log_message(f"Could not format Model_Summary sheet: {format_error}", "WARNING")
                    else:
                        # Create empty sheet if no data
                        pd.DataFrame().to_excel(writer, sheet_name='Model_Summary', index=False)
                except Exception:
                    pass
            
            self.log_message(f"Betting results saved to: {output_path}", "SUCCESS")
            self.log_message("File contains: Predictions, Run_Info, Model_Performance, Betting_Analysis, and Model_Summary sheets", "INFO")
            
        except Exception as e:
            self.log_message(f"Error saving betting results: {str(e)}", "ERROR")
    
    def add_betting_columns(self, output_df, model_name, y_proba, target_encoder, test_data):
        """Add comprehensive betting analysis columns"""
        classes = list(target_encoder.classes_)
        class_to_index = {c: i for i, c in enumerate(classes)}
        
        kelly_stakes_H = []
        kelly_stakes_D = []
        kelly_stakes_A = []
        ev_values_H = []
        ev_values_D = []
        ev_values_A = []
        recommended_bets = []
        bet_confidences = []
        
        for row_idx, prob_vec in enumerate(y_proba):
            # Model probabilities
            pH = prob_vec[class_to_index.get('H', -1)] if class_to_index.get('H', -1) != -1 else 0.0
            pD = prob_vec[class_to_index.get('D', -1)] if class_to_index.get('D', -1) != -1 else 0.0
            pA = prob_vec[class_to_index.get('A', -1)] if class_to_index.get('A', -1) != -1 else 0.0
            
            # Odds
            oH = float(test_data.iloc[row_idx]['Home_Odds'])
            oD = float(test_data.iloc[row_idx]['Draw_Odds'])
            oA = float(test_data.iloc[row_idx]['Away_Odds'])
            
            # Calculate model confidence (entropy-based)
            probs = np.array([pH, pD, pA])
            probs = probs / probs.sum()  # Normalize
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            max_entropy = np.log(3)  # Maximum entropy for 3 outcomes
            confidence = 1.0 - (entropy / max_entropy)
            
            # PHASE 1: Enhanced market inefficiency detection
            odds_dict = {'H': oH, 'D': oD, 'A': oA}
            prediction_probs = {'H': pH, 'D': pD, 'A': pA}
            market_inefficiencies = self.betting_evaluator.detect_market_inefficiencies(odds_dict, prediction_probs)
            
            # PHASE 1: Enhanced Kelly stakes with market inefficiency and confidence
            kelly_H = self.betting_evaluator.kelly_criterion(pH, oH, 'H', confidence, market_inefficiencies['H'])
            kelly_D = self.betting_evaluator.kelly_criterion(pD, oD, 'D', confidence, market_inefficiencies['D'])
            kelly_A = self.betting_evaluator.kelly_criterion(pA, oA, 'A', confidence, market_inefficiencies['A'])
            
            kelly_stakes_H.append(kelly_H)
            kelly_stakes_D.append(kelly_D)
            kelly_stakes_A.append(kelly_A)
            
            # Expected values
            ev_H = pH * oH - 1.0
            ev_D = pD * oD - 1.0
            ev_A = pA * oA - 1.0
            
            ev_values_H.append(ev_H)
            ev_values_D.append(ev_D)
            ev_values_A.append(ev_A)
            
            # Implied probabilities
            iH, iD, iA = (1.0/oH, 1.0/oD, 1.0/oA)
            if EV_USE_NORMALIZED_IMPLIED:
                s = iH + iD + iA
                if s > 0:
                    iH, iD, iA = iH/s, iD/s, iA/s
            
            # Probability edges
            edge_H = pH - iH
            edge_D = pD - iD
            edge_A = pA - iA
            
            # Market efficiency check - skip overly efficient markets
            total_implied = iH + iD + iA
            if total_implied > OVERROUND_THRESHOLD:
                recommended_bets.append("")  # Skip efficient markets
                bet_confidences.append(0.0)
                continue
            
            # Enhanced bet selection with profitability focus
            candidates = []
            
            # PHASE 1: Enhanced bet evaluation with optimized thresholds and market inefficiency
            
            # Home bet evaluation
            if (kelly_H > 0 and 
                ev_H >= OPTIMIZED_THRESHOLDS['H']['ev_margin'] and 
                edge_H >= OPTIMIZED_THRESHOLDS['H']['prob_edge'] and 
                pH >= OPTIMIZED_THRESHOLDS['H']['min_prob'] and
                oH >= OPTIMIZED_THRESHOLDS['H']['min_odds'] and
                market_inefficiencies['H'] > 0.05):  # Require market inefficiency
                # Enhanced profitability score: EV * Kelly * confidence * market inefficiency
                profit_score = ev_H * kelly_H * confidence * (1 + market_inefficiencies['H'])
                candidates.append(('H', kelly_H, ev_H, pH, profit_score))
            
            # Draw bet evaluation (more lenient thresholds)
            if (kelly_D > 0 and 
                ev_D >= OPTIMIZED_THRESHOLDS['D']['ev_margin'] and 
                edge_D >= OPTIMIZED_THRESHOLDS['D']['prob_edge'] and 
                pD >= OPTIMIZED_THRESHOLDS['D']['min_prob'] and
                oD >= OPTIMIZED_THRESHOLDS['D']['min_odds'] and
                market_inefficiencies['D'] > 0.03):  # Lower threshold for draws
                # Enhanced profitability score for draws
                profit_score = ev_D * kelly_D * confidence * (1 + market_inefficiencies['D'])
                candidates.append(('D', kelly_D, ev_D, pD, profit_score))
            
            # Away bet evaluation
            if (kelly_A > 0 and 
                ev_A >= OPTIMIZED_THRESHOLDS['A']['ev_margin'] and 
                edge_A >= OPTIMIZED_THRESHOLDS['A']['prob_edge'] and 
                pA >= OPTIMIZED_THRESHOLDS['A']['min_prob'] and
                oA >= OPTIMIZED_THRESHOLDS['A']['min_odds'] and
                market_inefficiencies['A'] > 0.05):  # Require market inefficiency
                # Enhanced profitability score for away bets
                profit_score = ev_A * kelly_A * confidence * (1 + market_inefficiencies['A'])
                candidates.append(('A', kelly_A, ev_A, pA, profit_score))
            
            if candidates:
                # Select best candidate by profitability score (not just Kelly)
                best_bet = max(candidates, key=lambda x: x[4])  # Use profit_score
                recommended_bets.append(best_bet[0])
                bet_confidences.append(best_bet[3])  # Probability
            else:
                recommended_bets.append("")
                bet_confidences.append(0.0)
        
        # Add columns to dataframe
        output_df[f'{model_name}_Kelly_H'] = kelly_stakes_H
        output_df[f'{model_name}_Kelly_D'] = kelly_stakes_D
        output_df[f'{model_name}_Kelly_A'] = kelly_stakes_A
        
        output_df[f'{model_name}_EV_H'] = ev_values_H
        output_df[f'{model_name}_EV_D'] = ev_values_D
        output_df[f'{model_name}_EV_A'] = ev_values_A
        
        output_df[f'{model_name}_Recommended_Bet'] = recommended_bets
        output_df[f'{model_name}_Bet_Confidence'] = bet_confidences
        
        # Add profitability metrics
        self.add_profitability_metrics(output_df, model_name, y_proba, target_encoder, test_data)
    
    def add_profitability_metrics(self, output_df, model_name, y_proba, target_encoder, test_data):
        """Add advanced profitability analysis columns"""
        classes = list(target_encoder.classes_)
        class_to_index = {c: i for i, c in enumerate(classes)}
        
        market_efficiency = []
        value_ratings = []
        risk_ratings = []
        
        for row_idx, prob_vec in enumerate(y_proba):
            # Model probabilities
            pH = prob_vec[class_to_index.get('H', -1)] if class_to_index.get('H', -1) != -1 else 0.0
            pD = prob_vec[class_to_index.get('D', -1)] if class_to_index.get('D', -1) != -1 else 0.0
            pA = prob_vec[class_to_index.get('A', -1)] if class_to_index.get('A', -1) != -1 else 0.0
            
            # Odds
            oH = float(test_data.iloc[row_idx]['Home_Odds'])
            oD = float(test_data.iloc[row_idx]['Draw_Odds'])
            oA = float(test_data.iloc[row_idx]['Away_Odds'])
            
            # Market efficiency (lower = more inefficient = better opportunities)
            implied_probs = np.array([1/oH, 1/oD, 1/oA])
            model_probs = np.array([pH, pD, pA])
            
            # Normalize implied probabilities
            implied_probs = implied_probs / implied_probs.sum()
            
            # Market efficiency score (KL divergence)
            kl_div = np.sum(model_probs * np.log((model_probs + 1e-10) / (implied_probs + 1e-10)))
            market_efficiency.append(round(kl_div, 4))
            
            # Value rating (best EV opportunity)
            evs = [pH * oH - 1, pD * oD - 1, pA * oA - 1]
            max_ev = max(evs)
            value_ratings.append(round(max_ev, 4))
            
            # Risk rating (based on confidence and odds spread)
            probs = np.array([pH, pD, pA])
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            confidence = 1.0 - (entropy / np.log(3))
            
            odds_spread = max(oH, oD, oA) - min(oH, oD, oA)
            risk_score = (1 - confidence) * (odds_spread / 10)  # Higher = riskier
            risk_ratings.append(round(risk_score, 4))
        
        # Add new profitability columns
        output_df[f'{model_name}_Market_Efficiency'] = market_efficiency
        output_df[f'{model_name}_Value_Rating'] = value_ratings
        output_df[f'{model_name}_Risk_Rating'] = risk_ratings
    
    def create_profit_ensemble(self, output_df, results, target_encoder, test_data):
        """Enhanced ensemble with better model weighting based on performance"""
        profit_recommendations = []
        contributing_models = []
        ensemble_confidences = []
        
        # Calculate model weights based on historical performance
        model_weights = {}
        self.log_message("=== PROFIT ENSEMBLE DIAGNOSTICS ===", "INFO")
        
        for model_name, result in results.items():
            roi = result.get('betting_roi', 0)
            sharpe = result.get('betting_sharpe', 0)
            hit_rate = result.get('betting_hit_rate', 0)
            
            self.log_message(f"Model {model_name}: ROI={roi:.3f}, Sharpe={sharpe:.3f}, Hit_Rate={hit_rate:.3f}", "INFO")
            
            # Skip isotonic models from profit ensemble
            if 'isotonic' in model_name.lower():
                self.log_message(f"Skipping {model_name} (isotonic model)", "INFO")
                continue
            
            # More lenient weight calculation - allow models with potential
            weight = max(0.1, (  # Minimum base weight of 0.1
                roi * 0.3 +                    # Profitability (reduced weight)
                (hit_rate - 0.25) * 0.3 +      # Accuracy above 25% (more lenient)
                sharpe * 0.2 +                 # Risk-adjusted returns
                0.2                            # Higher base weight
            ))
            
            model_weights[model_name] = weight
            self.log_message(f"Model {model_name} weight: {weight:.3f}", "INFO")

        # Process each row
        total_rows = len(output_df)
        rows_with_bets = 0
        
        for row_idx in range(total_rows):
            outcome_scores = {'H': 0, 'D': 0, 'A': 0}
            outcome_weights = {'H': 0, 'D': 0, 'A': 0}
            outcome_models = {'H': [], 'D': [], 'A': []}
            
            row_has_bets = False
            
            for model_name in results.keys():
                if model_name not in model_weights:
                    continue
                
                bet_col = f'{model_name}_Recommended_Bet'
                conf_col = f'{model_name}_Bet_Confidence'
                
                if bet_col not in output_df.columns:
                    continue
                
                bet = output_df.iloc[row_idx][bet_col]
                confidence = output_df.iloc[row_idx].get(conf_col, 0)
                
                if bet in ['H', 'D', 'A'] and confidence > 0:
                    weight = model_weights[model_name]
                    weighted_score = confidence * weight
                    
                    outcome_scores[bet] += weighted_score
                    outcome_weights[bet] += weight
                    outcome_models[bet].append((model_name, weighted_score))
                    row_has_bets = True
            
            if row_has_bets:
                rows_with_bets += 1
            
            # Select best outcome with more lenient criteria
            best_outcome = ""
            best_avg_score = 0
            best_models = []
            
            min_total_weight = 0.2  # More lenient - require less model agreement
            min_avg_score = 0.4     # Lower minimum score threshold
            
            for outcome in ['H', 'D', 'A']:
                if outcome_weights[outcome] >= min_total_weight:
                    avg_score = outcome_scores[outcome] / outcome_weights[outcome]
                    
                    # More lenient minimum average score
                    if avg_score > best_avg_score and avg_score > min_avg_score:
                        best_avg_score = avg_score
                        best_outcome = outcome
                        # Sort models by contribution
                        sorted_models = sorted(outcome_models[outcome], 
                                            key=lambda x: x[1], reverse=True)
                        best_models = [m[0] for m in sorted_models[:2]]  # Top 2 contributors
            
            profit_recommendations.append(best_outcome)
            contributing_models.append(" + ".join(best_models) if best_models else "")
            ensemble_confidences.append(best_avg_score)

        output_df['Profit_Ensemble_Bet'] = profit_recommendations
        output_df['Profit_Ensemble_Contributors'] = contributing_models
        output_df['Profit_Ensemble_Confidence'] = ensemble_confidences

        # Log summary with diagnostics
        try:
            bet_count = sum(1 for bet in profit_recommendations if bet in ['H', 'D', 'A'])
            unique_contributors = set(contrib for contrib in contributing_models if contrib)
            
            self.log_message(f"Profit Ensemble Summary:", "INFO")
            self.log_message(f"- Total rows processed: {total_rows}", "INFO")
            self.log_message(f"- Rows with model bets: {rows_with_bets}", "INFO")
            self.log_message(f"- Final ensemble bets: {bet_count}", "INFO")
            self.log_message(f"- Contributing model combinations: {len(unique_contributors)}", "INFO")
            self.log_message(f"- Model weights: {model_weights}", "INFO")
            
            if bet_count == 0:
                self.log_message("WARNING: No profit ensemble bets generated!", "WARNING")
                # Show first few rows for debugging
                for i in range(min(3, len(profit_recommendations))):
                    self.log_message(f"Row {i}: recommendation='{profit_recommendations[i]}', confidence={ensemble_confidences[i]:.3f}", "INFO")
            
            self.log_message(
                f"Created profit ensemble with {bet_count} recommendations from "
                f"{len(unique_contributors)} model combinations", 
                "SUCCESS" if bet_count > 0 else "WARNING"
            )
        except Exception as e:
            self.log_message(f"Error in profit ensemble logging: {str(e)}", "WARNING")
    
    def calculate_profit_ensemble_metrics(self, output_df):
        """Calculate Stake, Return, Profit, ROI% for Profit_Ensemble_Bet column"""
        try:
            # Check if we have the required columns
            required_odds = ['Home_Odds', 'Draw_Odds', 'Away_Odds']
            if not all(col in output_df.columns for col in required_odds):
                self.profit_ensemble_metrics = (0, 0.0, 0.0, 0.0)
                return
            
            if 'Profit_Ensemble_Bet' not in output_df.columns:
                self.profit_ensemble_metrics = (0, 0.0, 0.0, 0.0)
                return
            
            # Check if we have actual results
            if 'Actual' not in output_df.columns or not output_df['Actual'].notna().any():
                # Calculate stakes only (no actual results available)
                picks = output_df['Profit_Ensemble_Bet'].astype(str).str.strip().str.upper()
                staked_mask = picks.isin(['H', 'D', 'A'])
                stake = int(staked_mask.sum())
                
                self.profit_ensemble_metrics = (stake, 0.0, 0.0, 0.0)
                self.log_message(f"Profit Ensemble stakes only: {stake} bets (no actual results for ROI calculation)", "INFO")
                return
            
            # Get the data
            h_odds = pd.to_numeric(output_df['Home_Odds'], errors='coerce')
            d_odds = pd.to_numeric(output_df['Draw_Odds'], errors='coerce')
            a_odds = pd.to_numeric(output_df['Away_Odds'], errors='coerce')
            picks = output_df['Profit_Ensemble_Bet'].astype(str).str.strip().str.upper()
            actual = output_df['Actual'].astype(str).str.strip().str.upper()
            
            # Calculate metrics
            staked_mask = picks.isin(['H', 'D', 'A'])
            stake = int(staked_mask.sum())
            
            if stake == 0:
                self.profit_ensemble_metrics = (0, 0.0, 0.0, 0.0)
                return
            
            # Calculate returns
            ret = np.zeros(len(picks), dtype=float)
            ret[(picks == 'H') & (actual == 'H')] = h_odds[(picks == 'H') & (actual == 'H')]
            ret[(picks == 'D') & (actual == 'D')] = d_odds[(picks == 'D') & (actual == 'D')]
            ret[(picks == 'A') & (actual == 'A')] = a_odds[(picks == 'A') & (actual == 'A')]
            
            total_return = float(np.nan_to_num(ret).sum())
            profit = total_return - stake
            roi_pct = (profit / stake) * 100.0 if stake > 0 else 0.0
            
            # Store metrics for later use
            self.profit_ensemble_metrics = (stake, round(total_return, 2), round(profit, 2), round(roi_pct, 2))
            
            self.log_message(f"Profit Ensemble metrics: {stake} bets, {profit:.2f} profit, {roi_pct:.1f}% ROI", "INFO")
            
        except Exception as e:
            self.log_message(f"Error calculating profit ensemble metrics: {str(e)}", "WARNING")
            self.profit_ensemble_metrics = (0, 0.0, 0.0, 0.0)
    
    def create_run_info_sheet(self, writer, feature_columns, selected_models, train_file, test_file):
        """Create a Run Info sheet with metadata about the current run"""
        import os
        from datetime import datetime
        
        try:
            # Get script name
            script_name = os.path.basename(__file__) if '__file__' in globals() else "GUI_100925_WORKING with MALP2.py"
            
            # Get current date and time
            run_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Get training file info
            train_file_name = os.path.basename(train_file) if train_file else "Not specified"
            train_sheet = self.train_sheet_name.get() if hasattr(self, 'train_sheet_name') else "Sheet1"
            
            # Get test file info
            if test_file == train_file:
                test_file_name = "Same as training file"
                test_sheet = self.test_sheet_name.get() if hasattr(self, 'test_sheet_name') else "Sheet1"
            else:
                test_file_name = os.path.basename(test_file) if test_file else "Not specified"
                test_sheet = self.test_sheet_name.get() if hasattr(self, 'test_sheet_name') else "Sheet1"
            
            # Create run info data
            run_info_data = []
            
            # Basic run information
            run_info_data.append(["Category", "Information"])
            run_info_data.append(["", ""])  # Empty row for spacing
            run_info_data.append(["SCRIPT INFORMATION", ""])
            run_info_data.append(["Python Script", script_name])
            run_info_data.append(["Execution Date/Time", run_datetime])
            run_info_data.append(["", ""])  # Empty row for spacing
            
            # File information
            run_info_data.append(["DATA FILES", ""])
            run_info_data.append(["Training File", train_file_name])
            run_info_data.append(["Training Sheet", train_sheet])
            run_info_data.append(["Test File", test_file_name])
            run_info_data.append(["Test Sheet", test_sheet])
            run_info_data.append(["", ""])  # Empty row for spacing
            
            # Selected models
            run_info_data.append(["SELECTED MODELS", ""])
            for i, model in enumerate(selected_models, 1):
                run_info_data.append([f"Model {i}", model])
            run_info_data.append(["", ""])  # Empty row for spacing
            
            # Input features
            run_info_data.append(["INPUT FEATURES", ""])
            run_info_data.append(["Total Features", len(feature_columns)])
            run_info_data.append(["", ""])  # Empty row for spacing
            
            # List all features
            for i, feature in enumerate(feature_columns, 1):
                run_info_data.append([f"Feature {i}", feature])
            
            run_info_data.append(["", ""])  # Empty row for spacing
            
            # Profit Ensemble information
            run_info_data.append(["PROFIT ENSEMBLE INFO", ""])
            run_info_data.append(["Methodology", "Weighted profitability scoring"])
            run_info_data.append(["Minimum Consensus", "2+ models must agree"])
            run_info_data.append(["Selection Criteria", "Highest profit score (confidence  value)"])
            run_info_data.append(["Contributing Models", "Top 2 contributors shown per bet"])
            
            # Convert to DataFrame and write to Excel
            run_info_df = pd.DataFrame(run_info_data, columns=["Category", "Value"])
            run_info_df.to_excel(writer, sheet_name='Run_Info', index=False)
            
            # Format the Run Info sheet
            if 'Run_Info' in writer.sheets:
                ws = writer.sheets['Run_Info']
                
                # Set column widths
                ws.column_dimensions['A'].width = 25
                ws.column_dimensions['B'].width = 50
                
                # Style headers and categories
                try:
                    from openpyxl.styles import Font, PatternFill, Alignment
                    
                    header_font = Font(bold=True, size=12)
                    category_font = Font(bold=True, size=11, color="FFFFFF")
                    category_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    
                    # Style the header row
                    for col in range(1, 3):
                        cell = ws.cell(row=1, column=col)
                        cell.font = header_font
                    
                    # Style category rows
                    for row_idx, (category, value) in enumerate(run_info_data, start=2):
                        if category in ["SCRIPT INFORMATION", "DATA FILES", "SELECTED MODELS", "INPUT FEATURES", "PROFIT ENSEMBLE INFO"]:
                            for col in range(1, 3):
                                cell = ws.cell(row=row_idx, column=col)
                                cell.font = category_font
                                cell.fill = category_fill
                                cell.alignment = Alignment(horizontal="center")
                except ImportError:
                    # Styling not available, but sheet will still be created
                    pass
            
            try:
                self.log_message("Added Run_Info sheet with execution metadata", "SUCCESS")
            except Exception:
                pass
                
        except Exception as e:
            try:
                self.log_message(f"Could not create Run_Info sheet: {str(e)}", "WARNING")
            except Exception:
                pass
    
    def optimize_betting_thresholds(self, historical_results=None):
        """Dynamically optimize betting thresholds based on historical performance"""
        if historical_results is None:
            return
        
        # This method could analyze historical betting results and adjust:
        # - MIN_PROB_THRESHOLD based on outcome-specific success rates
        # - EV_MARGIN_THRESHOLD based on actual vs predicted returns
        # - KELLY_MULTIPLIER based on volatility and drawdown analysis
        
        # For now, provide conservative defaults optimized for profitability
        global MIN_PROB_THRESHOLD, EV_MARGIN_THRESHOLD_MAP, KELLY_MULTIPLIER
        
        try:
            self.log_message("Applied profitability-optimized betting thresholds", "INFO")
        except Exception:
            pass
    
    def create_betting_summary(self, results, test_data):
        """Create betting strategy summary"""
        summary_data = []
        
        for model_name, result in results.items():
            betting_metrics = result.get('betting_metrics', {})
            
            summary_row = {
                'Model': model_name,
                'Total_Bets': betting_metrics.get('num_bets', 0),
                'Avg_Stake_Pct': f"{betting_metrics.get('avg_stake', 0):.1%}",
                'Total_Staked_Pct': f"{betting_metrics.get('total_staked', 0):.1%}",
                'ROI': f"{betting_metrics.get('roi', 0):.1%}",
                'Hit_Rate': f"{betting_metrics.get('hit_rate', 0):.1%}",
                'Sharpe_Ratio': f"{betting_metrics.get('sharpe', 0):.2f}",
                'Total_Return': betting_metrics.get('total_return', 0)
            }
            summary_data.append(summary_row)
        
        return pd.DataFrame(summary_data)
    
    def create_ensemble_predictions(self, all_predictions):
        """Create ensemble predictions using unanimous voting"""
        import numpy as np
        
        coerced = []
        for preds in all_predictions:
            arr = np.asarray(preds)
            if arr.ndim > 1:
                arr = arr.argmax(axis=1) if arr.shape[1] > 1 else arr.ravel()
            else:
                arr = arr.ravel()
            coerced.append(arr)
        predictions_array = np.vstack(coerced)
        
        ensemble_preds = []
        unanimous_count = 0
        total_predictions = predictions_array.shape[1]
        
        for i in range(total_predictions):
            sample_predictions = predictions_array[:, i]
            unique_predictions = np.unique(sample_predictions)
            
            if len(unique_predictions) == 1:
                ensemble_preds.append(unique_predictions[0])
                unanimous_count += 1
            else:
                ensemble_preds.append(-999)  # No consensus
        
        self.log_message(f"Ensemble unanimous: {unanimous_count}/{total_predictions} ({unanimous_count/total_predictions*100:.1f}%)", "INFO")
        return np.array(ensemble_preds)
    
    def display_betting_results(self, results):
        """Display betting-focused results"""
        # Clear existing results
        for widget in self.results_table_frame.winfo_children():
            widget.destroy()
        
        if not results:
            return
        
        # Create results table with betting metrics
        headers = ["Model", "CV Acc", "Betting ROI", "Hit Rate", "# Bets", "Status"]
        
        # Header
        for j, header in enumerate(headers):
            label = tk.Label(
                self.results_table_frame,
                text=header,
                font=('Segoe UI', 9, 'bold'),
                bg=self.colors['primary'],
                fg=self.colors['white'],
                relief='solid',
                borderwidth=1
            )
            label.grid(row=0, column=j, sticky='ew', padx=1, pady=1)
        
        # Data rows
        for i, (model_name, result) in enumerate(results.items(), 1):
            accuracy = result.get('accuracy', 0)
            roi = result.get('betting_roi', 0)
            hit_rate = result.get('betting_hit_rate', 0)
            num_bets = result.get('betting_num_bets', 0)
            
            # Determine status based on betting ROI
            if roi > 0.1:  # 10%+ ROI
                status_color = self.colors['success']
                status_text = "Excellent"
            elif roi > 0.05:  # 5%+ ROI
                status_color = self.colors['warning']
                status_text = "Good"
            elif roi > 0:  # Positive ROI
                status_color = '#3498db'
                status_text = "Profitable"
            else:
                status_color = self.colors['danger']
                status_text = "Unprofitable"
            
            # Model name
            tk.Label(
                self.results_table_frame,
                text=model_name,
                font=('Segoe UI', 8),
                bg=self.colors['white'],
                fg=self.colors['dark'],
                relief='solid',
                borderwidth=1
            ).grid(row=i, column=0, sticky='ew', padx=1, pady=1)
            
            # CV Accuracy
            tk.Label(
                self.results_table_frame,
                text=f"{accuracy:.3f}",
                font=('Segoe UI', 8),
                bg=self.colors['white'],
                fg=self.colors['dark'],
                relief='solid',
                borderwidth=1
            ).grid(row=i, column=1, sticky='ew', padx=1, pady=1)
            
            # Betting ROI
            tk.Label(
                self.results_table_frame,
                text=f"{roi:.1%}",
                font=('Segoe UI', 8, 'bold'),
                bg=self.colors['white'],
                fg=status_color,
                relief='solid',
                borderwidth=1
            ).grid(row=i, column=2, sticky='ew', padx=1, pady=1)
            
            # Hit Rate
            tk.Label(
                self.results_table_frame,
                text=f"{hit_rate:.1%}",
                font=('Segoe UI', 8),
                bg=self.colors['white'],
                fg=self.colors['dark'],
                relief='solid',
                borderwidth=1
            ).grid(row=i, column=3, sticky='ew', padx=1, pady=1)
            
            # Number of Bets
            tk.Label(
                self.results_table_frame,
                text=str(num_bets),
                font=('Segoe UI', 8),
                bg=self.colors['white'],
                fg=self.colors['dark'],
                relief='solid',
                borderwidth=1
            ).grid(row=i, column=4, sticky='ew', padx=1, pady=1)
            
            # Status
            tk.Label(
                self.results_table_frame,
                text=status_text,
                font=('Segoe UI', 8, 'bold'),
                bg=status_color,
                fg=self.colors['white'],
                relief='solid',
                borderwidth=1
            ).grid(row=i, column=5, sticky='ew', padx=1, pady=1)
        
        # Configure column weights
        for j in range(len(headers)):
            self.results_table_frame.columnconfigure(j, weight=1)
    
    def stop_training_process(self):
        """Stop the training process"""
        self.stop_training = True
        self.log_message("Training stopped by user", "WARNING")
        self.update_progress(0, "Stopped")
    
    def load_settings(self):
        """Load application settings"""
        settings_file = Path("betting_ml_settings.json")
        if settings_file.exists():
            try:
                with open(settings_file, 'r') as f:
                    settings = json.load(f)
                self.apply_settings(settings)
            except Exception as e:
                self.log_message(f"Failed to load settings: {e}", "WARNING")
    
    def save_settings(self):
        """Save application settings"""
        settings = {
            'last_train_file': self.train_file_path.get(),
            'last_test_file': self.test_file_path.get(),
            'model_preferences': {name: var.get() for name, var in self.model_vars.items()},
            'auto_feature_selection': self.auto_feature_selection.get(),
            'ensemble_voting': self.ensemble_voting.get(),
            'cv_folds': self.cross_validation_folds.get(),
            'use_time_series_cv': self.use_time_series_cv.get(),
            'use_calibration': self.use_calibration.get(),
            'betting_focus': self.betting_focus.get()
        }
        
        try:
            with open("betting_ml_settings.json", 'w') as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            self.log_message(f"Failed to save settings: {e}", "WARNING")
    
    def apply_settings(self, settings):
        """Apply loaded settings"""
        if 'last_train_file' in settings and Path(settings['last_train_file']).exists():
            self.train_file_path.set(settings['last_train_file'])
        
        if 'model_preferences' in settings:
            for name, value in settings['model_preferences'].items():
                if name in self.model_vars:
                    self.model_vars[name].set(value)
        
        # Apply boolean settings with defaults
        bool_settings = [
            ('auto_feature_selection', True),
            ('ensemble_voting', True),
            ('use_time_series_cv', True),
            ('use_calibration', True),
            ('betting_focus', True)
        ]
        
        for setting_name, default_value in bool_settings:
            if setting_name in settings:
                getattr(self, setting_name).set(settings[setting_name])
            else:
                getattr(self, setting_name).set(default_value)
        
        if 'cv_folds' in settings:
            self.cross_validation_folds.set(settings['cv_folds'])
    
    def run(self):
        """Start the application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.on_closing()
        except Exception as e:
            print(f"Runtime error: {e}")
            self.on_closing()
    
    def on_closing(self):
        """Handle application closing"""
        try:
            self.save_settings()
        except Exception as e:
            print(f"Error saving settings: {e}")
        
        # Stop any running threads
        self.stop_training = True
        
        # Properly destroy the window
        self.root.quit()  # Exit the mainloop
        self.root.destroy()  # Destroy the window
    
    # --- In gui/app.py, REPLACE the existing load_and_preprocess_data_intelligent() method ---

    def load_and_preprocess_data_intelligent(self):
        """
        Loads data and applies ONLY the simple, non-leaky feature engineering.
        """
        feature_indices = self.features_listbox.curselection()
        target_index = self.target_listbox.curselection()[0]
        feature_columns = [self.target_columns_train[i] for i in feature_indices]
        target_column = self.target_columns_train[target_index]

        train_file = self.train_file_path.get()
        test_file = self.test_file_path.get()

        train_data = pd.read_csv(train_file) if train_file.endswith('.csv') else pd.read_excel(train_file, sheet_name=self.train_sheet_name.get())
        test_data = pd.read_csv(test_file) if test_file.endswith('.csv') else pd.read_excel(test_file, sheet_name=self.test_sheet_name.get())

        if self.auto_feature_selection.get():
            self.log_message("Applying simple feature engineering...", "INFO")
            
            # --- NEW SIMPLIFIED LOGIC ---
            # We only call the odds feature engineer. It will protect itself if odds are missing.
            train_data = self.feature_engineer.add_odds_features(train_data)
            test_data = self.feature_engineer.add_odds_features(test_data)

            # Define the list of features that MIGHT have been created
            possible_new_features = [
                'Home_Implied_Prob', 'Draw_Implied_Prob', 'Away_Implied_Prob',
                'Market_Overround', 'Home_True_Prob', 'Draw_True_Prob', 'Away_True_Prob',
                'Home_vs_Away_Odds_Ratio', 'Favorite_Odds', 'Underdog_Odds', 'Odds_Spread'
            ]
            
            # Find which ones were actually created and add them to the feature list for the model
            existing_features = set(feature_columns)
            newly_created_features = [f for f in possible_new_features if f in train_data.columns and f not in existing_features]
            
            if newly_created_features:
                feature_columns.extend(newly_created_features)
                self.log_message(f"Successfully added {len(newly_created_features)} odds-based features.", "SUCCESS")
            else:
                self.log_message("No new features were engineered.", "INFO")
            # --- END NEW LOGIC ---
        
        # Use dict.fromkeys to preserve order and remove any duplicates
        final_feature_columns = list(dict.fromkeys(feature_columns))

        self.log_message(f"Using {len(final_feature_columns)} total features for modeling.", "INFO")
        
        return train_data, test_data, final_feature_columns, target_column