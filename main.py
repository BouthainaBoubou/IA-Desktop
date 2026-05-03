import tkinter as tk
from tkinter import ttk
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # Force l'utilisation du backend TkAgg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score
from statsmodels.tsa.arima.model import ARIMA
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
import os

# Set environment variable to avoid memory leak
os.environ['OMP_NUM_THREADS'] = '1'

# Configuration de matplotlib
plt.style.use('default')  # Utilisation du style par défaut
plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 100
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['axes.facecolor'] = '#f0f0f0'
plt.rcParams['figure.facecolor'] = '#f0f0f0'

class AutoPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AutoIA - Prédiction Automobile")
        self.root.geometry("1200x800")
        self.root.configure(bg="#f0f0f0")
        
        # Generate sample automobile data
        self.generate_data()
        
        # Dictionary to store input values for each algorithm
        self.saved_inputs = {}
        self.saved_values = {}
        
        # Create main container with fixed height
        self.main_container = tk.Frame(self.root, bg="#f0f0f0", height=800)
        self.main_container.pack(fill='both', expand=True)
        self.main_container.pack_propagate(False)
        
        # Create graph frame at the top with fixed height
        self.graph_frame = tk.Frame(self.main_container, bg="#f0f0f0", height=500)
        self.graph_frame.pack(side=tk.TOP, fill='both', expand=True)
        self.graph_frame.pack_propagate(False)
        
        # Create input frame at the bottom with fixed height
        self.input_frame = tk.Frame(self.main_container, bg="#f0f0f0", height=300)
        self.input_frame.pack(side=tk.BOTTOM, fill='x')
        self.input_frame.pack_propagate(False)
        
        # Start with title page
        self.show_title_page()
    
    def generate_data(self):
        np.random.seed(42)
        n_samples = 200
        
        # Generate random automobile data
        self.data = pd.DataFrame({
            'taille_moteur': np.random.uniform(1.0, 5.0, n_samples),
            'puissance': np.random.uniform(60, 300, n_samples),
            'poids': np.random.uniform(1000, 2500, n_samples),
            'prix': np.random.uniform(10000, 50000, n_samples)
        })
        
        # Add some correlation to make predictions meaningful
        self.data['prix'] = (self.data['taille_moteur'] * 5000 + 
                            self.data['puissance'] * 100 + 
                            self.data['poids'] * 10 + 
                            np.random.normal(0, 5000, n_samples))
    
    def clear_frames(self):
        # Clear input frame
        for widget in self.input_frame.winfo_children():
            widget.destroy()
        
        # Clear graph frame
        for widget in self.graph_frame.winfo_children():
            widget.destroy()
    
    def show_title_page(self):
        # Clear frames
        self.clear_frames()
        
        # Create a main container for better organization
        main_container = tk.Frame(self.graph_frame, bg="#f0f0f0")
        main_container.pack(expand=True, fill='both', pady=20)
        
        # University name at the top with special styling
        university_label = tk.Label(
            main_container,
            text="Ecole Marocaine des Sciences de l'ingénieur",
            font=("Helvetica", 28, "bold"),
            bg="#f0f0f0",
            fg="#1a237e"  # Deep blue color for emphasis
        )
        university_label.pack(pady=(20,30))
        
        # Main title
        title_label = tk.Label(
            main_container,
            text="AutoIA\nPrédiction Automobile",
            font=("Helvetica", 24, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        title_label.pack(pady=20)
        
        # Create a frame for author and supervisor information
        info_frame = tk.Frame(main_container, bg="#f0f0f0", pady=20)
        info_frame.pack(pady=20)
        
        # Author information with better styling
        author_label = tk.Label(
            info_frame,
            text="Réalisé par :",
            font=("Helvetica", 16, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        author_label.pack()
        
        author_name = tk.Label(
            info_frame,
            text="BOUARGANE Bouthaina",
            font=("Helvetica", 16),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        author_name.pack(pady=(5,15))
        
        # Supervisor information with better styling
        supervisor_label = tk.Label(
            info_frame,
            text="Encadré par :",
            font=("Helvetica", 16, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        supervisor_label.pack()
        
        supervisor_name = tk.Label(
            info_frame,
            text="Dr EL MKHALET Mouna",
            font=("Helvetica", 16),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        supervisor_name.pack(pady=5)
        
        # Navigation buttons frame at the bottom
        nav_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
        nav_frame.pack(side='bottom', fill='x', pady=20)
        
        # Exit button (left)
        exit_button = tk.Button(
            nav_frame,
            text="❌ Sortir",
            command=self.root.destroy,
            font=("Helvetica", 12),
            bg="#e74c3c",
            fg="white",
            width=15,
            height=2
        )
        exit_button.pack(side=tk.LEFT, padx=20)
        
        # Enter button (right)
        enter_button = tk.Button(
            nav_frame,
            text="➡️ Entrer",
            command=self.show_algorithm_page,
            font=("Helvetica", 12),
            bg="#2ecc71",
            fg="white",
            width=15,
            height=2
        )
        enter_button.pack(side=tk.RIGHT, padx=20)
    
    def show_algorithm_page(self):
        # Clear frames
        self.clear_frames()
        
        # Title at the top
        title_label = tk.Label(
            self.graph_frame,
            text="Choisissez un Algorithme",
            font=("Helvetica", 20, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        title_label.pack(pady=20)
        
        # Algorithms frame in the middle
        algo_frame = tk.Frame(self.graph_frame, bg="#f0f0f0")
        algo_frame.pack(pady=20)
        
        # Algorithm buttons with icons
        algorithms = [
            ("📈 Régression Linéaire", self.show_linear_regression),
            ("🌳 Random Forest", self.show_random_forest),
            ("🔍 Clustering", self.show_clustering),
            ("📊 ARIMA", self.show_arima),
            ("✅ Validation Croisée", self.show_cross_validation),
            ("🧠 Réseau de Neurones", self.show_neural_network)
        ]
        
        for i, (name, command) in enumerate(algorithms):
            btn = tk.Button(
                algo_frame,
                text=name,
                command=command,
                font=("Helvetica", 12),
                bg="#3498db",
                fg="white",
                width=20,
                height=2
            )
            btn.grid(row=i//2, column=i%2, padx=10, pady=10)
        
        # Navigation buttons frame at the bottom
        nav_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
        nav_frame.pack(side='bottom', fill='x', pady=20)
        
        # Back button (left)
        back_button = tk.Button(
            nav_frame,
            text="⬅️ Retour",
            command=self.show_title_page,
            font=("Helvetica", 12),
            bg="#e67e22",
            fg="white",
            width=15,
            height=2
        )
        back_button.pack(side=tk.LEFT, padx=20)
        
        # Exit button (right)
        exit_button = tk.Button(
            nav_frame,
            text="❌ Sortir",
            command=self.root.destroy,
            font=("Helvetica", 12),
            bg="#e74c3c",
            fg="white",
            width=15,
            height=2
        )
        exit_button.pack(side=tk.RIGHT, padx=20)

    def save_input_values(self, algorithm_name, inputs, extra_entries):
        # Save regular inputs
        saved_values = []
        for entry in inputs:
            saved_values.append(entry.get())
        
        # Save extra inputs if they exist
        extra_values = []
        if extra_entries:
            for entry in extra_entries:
                extra_values.append(entry.get())
        
        # Store in dictionary
        self.saved_inputs[algorithm_name] = {
            'regular': saved_values,
            'extra': extra_values
        }

    def restore_input_values(self, algorithm_name, inputs, extra_entries):
        if algorithm_name in self.saved_inputs:
            # Restore regular inputs
            saved_values = self.saved_inputs[algorithm_name]['regular']
            for entry, value in zip(inputs, saved_values):
                entry.delete(0, tk.END)
                entry.insert(0, value)
            
            # Restore extra inputs if they exist
            if extra_entries and 'extra' in self.saved_inputs[algorithm_name]:
                extra_values = self.saved_inputs[algorithm_name]['extra']
                for entry, value in zip(extra_entries, extra_values):
                    entry.delete(0, tk.END)
                    entry.insert(0, value)

    def show_algorithm_interface(self, title, predict_func, show_graph_func, show_score_func, extra_inputs=None):
        # Clear all frames
        self.clear_frames()
        
        # Store current algorithm info
        self.current_algorithm = {
            'title': title,
            'predict': predict_func,
            'graph': show_graph_func,
            'score': show_score_func,
            'extra_inputs': extra_inputs
        }
        
        # Create main container in graph_frame
        main_container = tk.Frame(self.graph_frame, bg="#f0f0f0")
        main_container.pack(expand=True, fill='both', pady=20)
        
        # Title at the top
        title_label = tk.Label(
            main_container,
            text=title,
            font=("Helvetica", 24, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50"
        )
        title_label.pack(pady=20)
        
        # Input fields container in the middle
        input_container = tk.Frame(main_container, bg="#f0f0f0")
        input_container.pack(pady=10)
        
        # Input fields with min/max
        inputs = []
        features = ['taille_moteur', 'puissance', 'poids']
        feature_names = ['Taille du moteur', 'Puissance', 'Poids']
        
        # Create a frame for each feature
        for i, (feature, name) in enumerate(zip(features, feature_names)):
            feature_frame = tk.Frame(input_container, bg="#f0f0f0", pady=5)
            feature_frame.pack()
            
            # Feature name
            name_label = tk.Label(
                feature_frame,
                text=name,
                font=("Helvetica", 12, "bold"),
                bg="#f0f0f0",
                width=15,
                anchor='w'
            )
            name_label.pack(side=tk.LEFT, padx=5)
            
            # Min value
            min_entry = tk.Entry(feature_frame, font=("Helvetica", 12), width=8)
            min_entry.pack(side=tk.LEFT, padx=5)
            min_label = tk.Label(
                feature_frame,
                text="min",
                font=("Helvetica", 10),
                bg="#f0f0f0"
            )
            min_label.pack(side=tk.LEFT)
            inputs.append(min_entry)
            
            # Max value
            max_entry = tk.Entry(feature_frame, font=("Helvetica", 12), width=8)
            max_entry.pack(side=tk.LEFT, padx=5)
            max_label = tk.Label(
                feature_frame,
                text="max",
                font=("Helvetica", 10),
                bg="#f0f0f0"
            )
            max_label.pack(side=tk.LEFT)
            inputs.append(max_entry)
        
        # Extra inputs if needed
        extra_entries = []
        if extra_inputs:
            extra_frame = tk.Frame(input_container, bg="#f0f0f0", pady=5)
            extra_frame.pack()
            
            for i, (label_text, default) in enumerate(extra_inputs):
                param_frame = tk.Frame(extra_frame, bg="#f0f0f0", pady=5)
                param_frame.pack()
                
                label = tk.Label(
                    param_frame,
                    text=label_text,
                    font=("Helvetica", 12),
                    bg="#f0f0f0",
                    width=15,
                    anchor='w'
                )
                label.pack(side=tk.LEFT, padx=5)
                
                entry = tk.Entry(param_frame, font=("Helvetica", 12), width=8)
                entry.insert(0, str(default))
                entry.pack(side=tk.LEFT, padx=5)
                extra_entries.append(entry)
        
        # Store current inputs
        self.current_algorithm['inputs'] = inputs
        self.current_algorithm['extra_entries'] = extra_entries
        
        # Action buttons frame
        buttons_frame = tk.Frame(main_container, bg="#f0f0f0", pady=10)
        buttons_frame.pack()
        
        # Predict button with icon
        predict_button = tk.Button(
            buttons_frame,
            text="📊 Prédire le Prix",
            command=lambda: self.show_prediction(predict_func, inputs, extra_entries),
            font=("Helvetica", 12, "bold"),
            bg="#2ecc71",
            fg="white",
            width=15,
            height=2
        )
        predict_button.pack(side=tk.LEFT, padx=10)
        
        # Show graph button with icon
        graph_button = tk.Button(
            buttons_frame,
            text="📈 Afficher Graphique",
            command=lambda: self.show_graph(show_graph_func, extra_entries),
            font=("Helvetica", 12, "bold"),
            bg="#3498db",
            fg="white",
            width=15,
            height=2
        )
        graph_button.pack(side=tk.LEFT, padx=10)
        
        # Show score button with icon
        score_button = tk.Button(
            buttons_frame,
            text="🎯 Afficher Score",
            command=lambda: self.show_score(show_score_func, extra_entries),
            font=("Helvetica", 12, "bold"),
            bg="#9b59b6",
            fg="white",
            width=15,
            height=2
        )
        score_button.pack(side=tk.LEFT, padx=10)
        
        # Results frame
        self.result_frame = tk.Frame(main_container, bg="#f0f0f0", height=100)
        self.result_frame.pack(fill='x', pady=10)
        self.result_frame.pack_propagate(False)
        
        # Results label
        self.result_label = tk.Label(
            self.result_frame,
            text="",
            font=("Helvetica", 12),
            bg="#f0f0f0",
            justify=tk.LEFT,
            wraplength=600
        )
        self.result_label.pack(pady=10)
        
        # Navigation buttons frame at the bottom
        nav_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
        nav_frame.pack(side='bottom', fill='x', pady=20)
        
        # Back button (left)
        back_button = tk.Button(
            nav_frame,
            text="⬅️ Retour",
            command=self.show_algorithm_page,
            font=("Helvetica", 12),
            bg="#e67e22",
            fg="white",
            width=15,
            height=2
        )
        back_button.pack(side=tk.LEFT, padx=20)
        
        # Exit button (right)
        exit_button = tk.Button(
            nav_frame,
            text="❌ Sortir",
            command=self.root.destroy,
            font=("Helvetica", 12),
            bg="#e74c3c",
            fg="white",
            width=15,
            height=2
        )
        exit_button.pack(side=tk.RIGHT, padx=20)

    def show_prediction(self, predict_func, inputs, extra_entries):
        try:
            # Clear previous results
            self.result_label.config(text="")
            
            # Save current values
            if hasattr(self, 'current_algorithm'):
                title = self.current_algorithm['title']
                self.saved_values[title] = {
                    'regular': [entry.get() for entry in inputs],
                    'extra': [entry.get() for entry in extra_entries] if extra_entries else []
                }
            
            # Show prediction with current values
            predict_func(inputs, extra_entries)
            
        except ValueError as e:
            self.result_label.config(text=str(e))
        except Exception as e:
            self.result_label.config(text="Une erreur s'est produite lors de la prédiction")
            print(f"Erreur détaillée: {str(e)}")

    def show_graph(self, show_graph_func, extra_entries):
        try:
            # Sauvegarder les valeurs des extra_entries avant de détruire les frames
            extra_values = [entry.get() for entry in extra_entries] if extra_entries else []
            
            # Nettoyer les frames
            self.clear_frames()
            
            # Créer un conteneur pour le graphique avec une hauteur fixe
            graph_container = tk.Frame(self.graph_frame, bg="#f0f0f0", height=500)
            graph_container.pack(fill='both', expand=True)
            graph_container.pack_propagate(False)
            
            # Créer une nouvelle figure
            fig = plt.Figure(figsize=(10, 4), dpi=100)
            fig.clear()  # S'assurer que la figure est vide
            
            # Créer le canvas
            canvas = FigureCanvasTkAgg(fig, master=graph_container)
            canvas_widget = canvas.get_tk_widget()
            canvas_widget.pack(fill='both', expand=True)
            
            # Appeler la fonction de graphique spécifique à l'algorithme
            show_graph_func(extra_values, fig)
            
            # Redessiner le canvas
            canvas.draw()
            canvas.flush_events()
            
            # Créer un conteneur pour les boutons de navigation
            nav_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
            nav_frame.pack(side='bottom', fill='x', pady=20)
            
            # Bouton Retour
            back_button = tk.Button(
                nav_frame,
                text="⬅️ Retour",
                command=lambda: self.show_algorithm_interface(
                    self.current_algorithm['title'],
                    self.current_algorithm['predict'],
                    self.current_algorithm['graph'],
                    self.current_algorithm['score'],
                    self.current_algorithm['extra_inputs']
                ),
                font=("Helvetica", 12),
                bg="#e67e22",
                fg="white",
                width=15,
                height=2
            )
            back_button.pack(side=tk.LEFT, padx=20)
            
            # Bouton Sortir
            exit_button = tk.Button(
                nav_frame,
                text="❌ Sortir",
                command=self.root.destroy,
                font=("Helvetica", 12),
                bg="#e74c3c",
                fg="white",
                width=15,
                height=2
            )
            exit_button.pack(side=tk.RIGHT, padx=20)

        except Exception as e:
            print(f"Erreur détaillée: {str(e)}")
            self.clear_frames()
            
            # Afficher le message d'erreur
            error_label = tk.Label(
                self.input_frame,
                text=f"Erreur lors de l'affichage du graphique: {str(e)}",
                font=("Helvetica", 12),
                bg="#f0f0f0",
                fg="red"
            )
            error_label.pack(pady=20)
            
            # Boutons de navigation en cas d'erreur
            nav_frame = tk.Frame(self.input_frame, bg="#f0f0f0")
            nav_frame.pack(side='bottom', fill='x', pady=20)
            
            back_button = tk.Button(
                nav_frame,
                text="⬅️ Retour",
                command=lambda: self.show_algorithm_interface(
                    self.current_algorithm['title'],
                    self.current_algorithm['predict'],
                    self.current_algorithm['graph'],
                    self.current_algorithm['score'],
                    self.current_algorithm['extra_inputs']
                ),
                font=("Helvetica", 12),
                bg="#e67e22",
                fg="white",
                width=15,
                height=2
            )
            back_button.pack(side=tk.LEFT, padx=20)
            
            exit_button = tk.Button(
                nav_frame,
                text="❌ Sortir",
                command=self.root.destroy,
                font=("Helvetica", 12),
                bg="#e74c3c",
                fg="white",
                width=15,
                height=2
            )
            exit_button.pack(side=tk.RIGHT, padx=20)

    def show_score(self, show_score_func, extra_entries):
        try:
            # Clear previous results
            if hasattr(self, 'result_label'):
                self.result_label.config(text="")
            
            # Show score with current values
            show_score_func(extra_entries)
            
        except ValueError as e:
            if hasattr(self, 'result_label'):
                self.result_label.config(text=str(e))
        except Exception as e:
            if hasattr(self, 'result_label'):
                self.result_label.config(text=f"Une erreur s'est produite lors du calcul du score: {str(e)}")
            print(f"Erreur détaillée: {str(e)}")

    def show_linear_regression(self):
        def predict(inputs, extra_entries):
            try:
                # Get input values
                X = np.array([[
                    float(inputs[0].get()),  # min taille_moteur
                    float(inputs[2].get()),  # min puissance
                    float(inputs[4].get()),  # min poids
                    float(inputs[1].get()),  # max taille_moteur
                    float(inputs[3].get()),  # max puissance
                    float(inputs[5].get())   # max poids
                ]])
                
                # Train model with current data
                model = LinearRegression()
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Make prediction
                prediction = model.predict(X[:, :3])[0]  # Use min values for prediction
                
                # Show result
                self.result_label.config(text=f"Prix prédit: {prediction:.2f} €")
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
        
        def show_graph(extra_values, fig):
            try:
                # Train model
                model = LinearRegression()
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Make predictions
                y_pred = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                
                # Create plot
                ax = fig.add_subplot(111)
                ax.scatter(self.data['prix'], y_pred, color='blue', alpha=0.5, label='Points de données')
                ax.plot([self.data['prix'].min(), self.data['prix'].max()], 
                       [self.data['prix'].min(), self.data['prix'].max()], 
                       'r--', label='Ligne idéale')
                
                ax.set_xlabel('Prix réel', fontsize=12)
                ax.set_ylabel('Prix prédit', fontsize=12)
                ax.set_title('Régression Linéaire: Prix réel vs Prix prédit', fontsize=14)
                ax.legend()
                ax.grid(True)
                
            except Exception as e:
                print(f"Erreur détaillée: {str(e)}")
                raise Exception(f"Erreur lors de l'affichage du graphique: {str(e)}")
        
        def show_score(extra_entries):
            try:
                # Train model with current data
                model = LinearRegression()
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Calculate MSE
                y_pred = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                mse = mean_squared_error(self.data['prix'], y_pred)
                
                # Update result label with MSE
                self.result_label.config(text=f"Score MSE: {mse:.2f}")
            except Exception as e:
                self.result_label.config(text="Une erreur s'est produite lors du calcul du score")
                print(f"Erreur détaillée: {str(e)}")
        
        self.show_algorithm_interface(
            "Régression Linéaire",
            predict,
            show_graph,
            show_score
        )

    def show_random_forest(self):
        def predict(inputs, extra_entries):
            try:
                # Get input values
                X = np.array([[
                    float(inputs[0].get()),  # min taille_moteur
                    float(inputs[2].get()),  # min puissance
                    float(inputs[4].get()),  # min poids
                    float(inputs[1].get()),  # max taille_moteur
                    float(inputs[3].get()),  # max puissance
                    float(inputs[5].get())   # max poids
                ]])
                
                # Train model with current data
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Make prediction
                prediction = model.predict(X[:, :3])[0]  # Use min values for prediction
                
                # Show result
                self.result_label.config(text=f"Prix prédit: {prediction:.2f} €")
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
        
        def show_graph(extra_values, fig):
            try:
                # Train model
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Get feature importances
                importances = model.feature_importances_
                features = ['Taille moteur', 'Puissance', 'Poids']
                
                # Create plot
                ax = fig.add_subplot(111)
                bars = ax.bar(features, importances, color='blue')
                
                # Add value labels on top of bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2%}',
                           ha='center', va='bottom')
                
                ax.set_title('Importance des Caractéristiques - Random Forest', fontsize=14)
                ax.set_ylabel('Importance relative', fontsize=12)
                ax.grid(True, axis='y')
                
            except Exception as e:
                print(f"Erreur détaillée: {str(e)}")
                raise Exception(f"Erreur lors de l'affichage du graphique: {str(e)}")
        
        def show_score(extra_entries):
            try:
                # Train model with current data
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Calculate MSE
                y_pred = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                mse = mean_squared_error(self.data['prix'], y_pred)
                
                # Update result label with MSE
                self.result_label.config(text=f"Score MSE: {mse:.2f}")
            except Exception as e:
                self.result_label.config(text="Une erreur s'est produite lors du calcul du score")
                print(f"Erreur détaillée: {str(e)}")
        
        self.show_algorithm_interface(
            "Random Forest",
            predict,
            show_graph,
            show_score
        )

    def show_clustering(self):
        def predict(inputs, extra_entries):
            try:
                # Get input values
                X = np.array([[
                    (float(inputs[0].get()) + float(inputs[1].get())) / 2,  # moyenne taille_moteur
                    (float(inputs[2].get()) + float(inputs[3].get())) / 2,  # moyenne puissance
                    (float(inputs[4].get()) + float(inputs[5].get())) / 2,  # moyenne poids
                ]])
                k = int(extra_entries[0].get())
                
                # Create DataFrame with feature names
                X_df = pd.DataFrame(X, columns=['taille_moteur', 'puissance', 'poids'])
                
                # Train model with n_init=1 to avoid memory leak warning
                model = KMeans(n_clusters=k, random_state=42, n_init=1)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']])
                
                # Make prediction
                cluster = model.predict(X_df)[0]  # Use DataFrame for prediction
                
                # Get all cars in this cluster
                clusters = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                cluster_cars = self.data[clusters == cluster]
                
                # Calculate average price for this cluster
                avg_price = cluster_cars['prix'].mean()
                
                # Show simplified result
                result_text = f"Cluster {cluster + 1} - Prix moyen: {avg_price:.2f} €"
                
                # Update result label
                self.result_label.config(text=result_text)
                
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
        
        def show_graph(extra_values, fig):
            try:
                # Get the value of k from the saved values
                k = int(extra_values[0])
                
                # Prepare data
                X = self.data[['taille_moteur', 'puissance', 'poids']].values
                
                # Train model with n_init=1 to avoid memory leak warning
                model = KMeans(n_clusters=k, random_state=42, n_init=1)
                clusters = model.fit_predict(X)
                
                # Create a single plot
                ax = fig.add_subplot(111)
                
                # Plot data points
                scatter = ax.scatter(X[:, 0], X[:, 1], c=clusters, cmap='viridis', alpha=0.6)
                
                # Plot cluster centers
                centers = model.cluster_centers_
                ax.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, linewidths=3, label='Centres')
                
                # Add labels and title
                ax.set_xlabel('Taille du moteur (L)')
                ax.set_ylabel('Puissance (ch)')
                ax.set_title(f'Clustering (k={k})')
                
                # Add legend and colorbar
                ax.legend()
                fig.colorbar(scatter, label='Cluster')
                
                # Adjust layout
                fig.tight_layout()
                
            except Exception as e:
                print(f"Erreur détaillée Clustering: {str(e)}")
                raise Exception(f"Erreur lors de l'affichage du graphique Clustering: {str(e)}")
        
        def show_score(extra_entries):
            try:
                k = int(extra_entries[0].get())
                
                # Train model with n_init=1 to avoid memory leak warning
                model = KMeans(n_clusters=k, random_state=42, n_init=1)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']])
                
                # Calculate silhouette score
                from sklearn.metrics import silhouette_score
                clusters = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                silhouette = silhouette_score(self.data[['taille_moteur', 'puissance', 'poids']], clusters)
                
                # Show simplified score
                score_text = f"Score de qualité du clustering: {silhouette:.2f}"
                
                # Update result label
                self.result_label.config(text=score_text)
                
            except ValueError:
                self.result_label.config(text="Veuillez entrer une valeur de k valide")
            except Exception as e:
                self.result_label.config(text=f"Une erreur s'est produite lors du calcul du score: {str(e)}")
                print(f"Erreur détaillée: {str(e)}")
        
        # Nettoyer les frames avant de montrer l'interface
        self.clear_frames()
        
        # Afficher l'interface par défaut
        self.show_algorithm_interface(
            "Clustering",
            predict,
            show_graph,
            show_score,
            extra_inputs=[("Nombre de clusters (k)", "3")]
        )

    def show_arima(self):
        def predict(inputs, extra_entries):
            try:
                # Get ARIMA parameters
                p = int(extra_entries[0].get())
                d = int(extra_entries[1].get())
                q = int(extra_entries[2].get())
                
                # Create time series data
                data = self.data['prix'].values
                
                # Train model with current data
                model = ARIMA(data, order=(p,d,q))
                model_fit = model.fit()
                
                # Make prediction
                prediction = model_fit.forecast(steps=1)[0]
                
                # Show result
                self.result_label.config(text=f"Prix prédit: {prediction:.2f} €")
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
            except Exception as e:
                self.result_label.config(text=f"Erreur lors de la prédiction: {str(e)}")
                print(f"Erreur détaillée prédiction: {str(e)}")
        
        def show_graph(extra_values, fig):
            try:
                # Get ARIMA parameters from the saved values
                p = int(extra_values[0])
                d = int(extra_values[1])
                q = int(extra_values[2])
                
                # Create time series data
                data = self.data['prix'].values
                
                # Train model
                model = ARIMA(data, order=(p,d,q))
                model_fit = model.fit()
                
                # Get predictions
                predictions = model_fit.fittedvalues
                
                # Create plot
                ax = fig.add_subplot(111)
                
                # Plot actual values
                ax.plot(data, label='Prix réel', color='blue', alpha=0.7)
                
                # Plot predictions
                ax.plot(predictions, label='Prix prédit', color='red', alpha=0.7)
                
                # Add labels and title
                ax.set_xlabel('Index')
                ax.set_ylabel('Prix (€)')
                ax.set_title(f'ARIMA({p},{d},{q}) - Prédiction des Prix')
                ax.legend()
                ax.grid(True)
                
            except Exception as e:
                print(f"Erreur détaillée ARIMA: {str(e)}")
                raise Exception(f"Erreur lors de l'affichage du graphique ARIMA: {str(e)}")
        
        def show_score(extra_entries):
            try:
                # Get ARIMA parameters
                p = int(extra_entries[0].get())
                d = int(extra_entries[1].get())
                q = int(extra_entries[2].get())
                
                # Create time series data
                data = self.data['prix'].values
                
                # Train model with current data
                model = ARIMA(data, order=(p,d,q))
                model_fit = model.fit()
                
                # Calculate MSE
                y_pred = model_fit.fittedvalues
                mse = mean_squared_error(data, y_pred)
                
                # Show only MSE score
                self.result_label.config(text=f"Score MSE: {mse:.2f}")
                
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
            except Exception as e:
                self.result_label.config(text=f"Une erreur s'est produite lors du calcul du score: {str(e)}")
                print(f"Erreur détaillée score: {str(e)}")
        
        # Nettoyer les frames avant de montrer l'interface
        self.clear_frames()
        
        # Afficher l'interface par défaut
        self.show_algorithm_interface(
            "ARIMA",
            predict,
            show_graph,
            show_score,
            extra_inputs=[
                ("Paramètre p", "1"),
                ("Paramètre d", "1"),
                ("Paramètre q", "1")
            ]
        )

    def show_cross_validation(self):
        def predict(inputs, extra_entries):
            try:
                # Get input values
                X = np.array([[
                    float(inputs[0].get()),  # min taille_moteur
                    float(inputs[2].get()),  # min puissance
                    float(inputs[4].get()),  # min poids
                ]])
                
                # Train both models
                lr_model = LinearRegression()
                rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
                
                # Calculate MSE for both models
                lr_model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                rf_model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                lr_pred = lr_model.predict(X)
                rf_pred = rf_model.predict(X)
                
                lr_mse = mean_squared_error([self.data['prix'].mean()], lr_pred)
                rf_mse = mean_squared_error([self.data['prix'].mean()], rf_pred)
                
                # Show results
                self.result_label.config(text=f"Régression Linéaire:\nMSE: {lr_mse:.2f}\n\nRandom Forest:\nMSE: {rf_mse:.2f}")
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
        
        def show_graph(extra_entries, fig):
            # Train both models
            lr_model = LinearRegression()
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            
            # Calculate cross-validation scores
            lr_scores = cross_val_score(lr_model, self.data[['taille_moteur', 'puissance', 'poids']], 
                                      self.data['prix'], cv=5, scoring='neg_mean_squared_error')
            rf_scores = cross_val_score(rf_model, self.data[['taille_moteur', 'puissance', 'poids']], 
                                      self.data['prix'], cv=5, scoring='neg_mean_squared_error')
            
            # Convert to positive MSE
            lr_mse = -lr_scores
            rf_mse = -rf_scores
            
            # Plot cross-validation scores
            ax = fig.add_subplot(111)
            x = np.arange(5)
            width = 0.35
            
            ax.bar(x - width/2, lr_mse, width, label='Régression Linéaire', color='blue')
            ax.bar(x + width/2, rf_mse, width, label='Random Forest', color='green')
            
            ax.set_title('Scores de Validation Croisée')
            ax.set_xlabel('Fold')
            ax.set_ylabel('MSE')
            ax.set_xticks(x)
            ax.set_xticklabels([f'Fold {i+1}' for i in range(5)])
            ax.legend()
            ax.grid(True)
        
        def show_score(extra_entries):
            try:
                # Train both models
                lr_model = LinearRegression()
                rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
                
                # Calculate MSE for both models
                lr_model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                rf_model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                lr_pred = lr_model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                rf_pred = rf_model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                
                lr_mse = mean_squared_error(self.data['prix'], lr_pred)
                rf_mse = mean_squared_error(self.data['prix'], rf_pred)
                
                # Update result label with both scores
                self.result_label.config(text=f"Régression Linéaire:\nMSE: {lr_mse:.2f}\n\nRandom Forest:\nMSE: {rf_mse:.2f}")
            except Exception as e:
                self.result_label.config(text="Une erreur s'est produite lors du calcul du score")
                print(f"Erreur détaillée: {str(e)}")
        
        self.show_algorithm_interface(
            "Validation Croisée",
            predict,
            show_graph,
            show_score
        )

    def show_neural_network(self):
        def predict(inputs, extra_entries):
            try:
                # Get input values
                X = np.array([[
                    float(inputs[0].get()),  # min taille_moteur
                    float(inputs[2].get()),  # min puissance
                    float(inputs[4].get()),  # min poids
                    float(inputs[1].get()),  # max taille_moteur
                    float(inputs[3].get()),  # max puissance
                    float(inputs[5].get())   # max poids
                ]])
                
                # Train model with current data
                model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Make prediction
                prediction = model.predict(X[:, :3])[0]
                
                # Show result
                self.result_label.config(text=f"Prix prédit: {prediction:.2f} €")
            except ValueError:
                self.result_label.config(text="Veuillez entrer des valeurs numériques valides")
        
        def show_graph(extra_entries, fig):
            try:
                # Train model
                model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Make predictions
                y_pred = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                
                # Create plot
                ax = fig.add_subplot(111)
                ax.scatter(self.data['prix'], y_pred, alpha=0.5, label='Points de données')
                ax.plot([self.data['prix'].min(), self.data['prix'].max()], 
                        [self.data['prix'].min(), self.data['prix'].max()], 
                        'r--', label='Ligne idéale')
                
                ax.set_xlabel('Prix réel', fontsize=12)
                ax.set_ylabel('Prix prédit', fontsize=12)
                ax.set_title('Réseau de Neurones: Prix réel vs Prix prédit', fontsize=14)
                ax.legend()
                ax.grid(True)
                
            except Exception as e:
                print(f"Erreur détaillée: {str(e)}")
                raise Exception(f"Erreur lors de l'affichage du graphique: {str(e)}")
        
        def show_score(extra_entries):
            try:
                # Train model with current data
                model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
                model.fit(self.data[['taille_moteur', 'puissance', 'poids']], self.data['prix'])
                
                # Calculate MSE
                y_pred = model.predict(self.data[['taille_moteur', 'puissance', 'poids']])
                mse = mean_squared_error(self.data['prix'], y_pred)
                
                # Update result label with MSE
                self.result_label.config(text=f"Score MSE: {mse:.2f}")
            except Exception as e:
                self.result_label.config(text="Une erreur s'est produite lors du calcul du score")
                print(f"Erreur détaillée: {str(e)}")
        
        self.show_algorithm_interface(
            "Réseau de Neurones",
            predict,
            show_graph,
            show_score
        )

if __name__ == "__main__":
    root = tk.Tk()
    app = AutoPredictionApp(root)
    root.mainloop() 