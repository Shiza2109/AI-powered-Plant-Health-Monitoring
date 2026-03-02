import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.ensemble import (
    BaggingClassifier, AdaBoostClassifier, 
    GradientBoostingClassifier, StackingClassifier, RandomForestClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os
import pickle

# Import PyTorch for neural networks
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Import LightGBM and XGBoost
import lightgbm as lgb
import xgboost as xgb

# Configuration
DATASET_DIR = r'd:\MLProject\Disease_Detector'
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VALID_DIR = os.path.join(DATASET_DIR, 'valid')
TEST_DIR = os.path.join(DATASET_DIR, 'test')  # Optional test directory
IMAGE_SIZE = 224
BATCH_SIZE = 32

# Create models directory
MODELS_DIR = os.path.join(DATASET_DIR, 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)

# Classical ML Models Configuration
CLASSICAL_MODELS = {
    # 'KNN (k=5)': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    # 'KNN (k=10)': KNeighborsClassifier(n_neighbors=10, n_jobs=-1),
    # 'SVM (RBF)': SVC(kernel='rbf', C=1.0, verbose=1),
    # 'SVM (Linear)': SVC(kernel='linear', C=1.0, verbose=1),
    # 'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    # 'Perceptron': Perceptron(max_iter=1000, random_state=42, n_jobs=-1),
    # 'Bagging (DT)': BaggingClassifier(
    #     estimator=DecisionTreeClassifier(max_depth=10),
    #     n_estimators=20,
    #     n_jobs=-1
    # ),
    # 'AdaBoost': AdaBoostClassifier(
    #     estimator=DecisionTreeClassifier(max_depth=5),
    #     n_estimators=50,
    #     random_state=42
    # ),
    # 'Gradient Boosting': GradientBoostingClassifier(
    #     n_estimators=50,
    #     max_depth=5,
    #     learning_rate=0.1,
    #     random_state=42
    # ),
    # 'Random Forest': RandomForestClassifier(
    #     n_estimators=100,
    #     max_depth=20,
    #     random_state=42,
    #     n_jobs=-1
    # ),
    # 'LightGBM': lgb.LGBMClassifier(
    #     n_estimators=100,
    #     max_depth=10,
    #     learning_rate=0.1,
    #     random_state=42,
    #     n_jobs=-1
    # ),
    # 'XGBoost': xgb.XGBClassifier(
    #     n_estimators=100,
    #     max_depth=10,
    #     learning_rate=0.1,
    #     random_state=42,
    #     n_jobs=-1
    # )
}

# PyTorch Neural Network wrapper classes (sklearn-compatible)
class SimpleNN:
    """Simple Neural Network with 1 hidden layer (sklearn-compatible wrapper)"""
    def __init__(self, input_dim, num_classes):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
    def build_model(self):
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, self.num_classes)
        ).to(self.device)
    
    def fit(self, X, y, X_val=None, y_val=None, epochs=10, batch_size=32, verbose=0):
        if self.model is None:
            self.build_model()
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        # Validation tensors if provided
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.LongTensor(y_val).to(self.device)
        
        # Create DataLoader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for X_batch, y_batch in dataloader:
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == y_batch).sum().item()
                total += y_batch.size(0)
            
            train_loss = total_loss / len(dataloader)
            train_acc = correct / total
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validation
            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor).item()
                    _, val_predicted = torch.max(val_outputs.data, 1)
                    val_acc = (val_predicted == y_val_tensor).sum().item() / y_val_tensor.size(0)
                    self.val_losses.append(val_loss)
                    self.val_accs.append(val_acc)
                self.model.train()
            
            if verbose > 0 and (epoch + 1) % 2 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}, Loss: {train_loss:.4f}")
    
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1)
        return predictions.cpu().numpy()
    
    def predict_proba(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probas = torch.softmax(outputs, dim=1)
        return probas.cpu().numpy()
    
    def score(self, X, y):
        predictions = self.predict(X)
        return accuracy_score(y, predictions)

class DeepNN:
    """Deep Neural Network with 4 layers (sklearn-compatible wrapper)"""
    def __init__(self, input_dim, num_classes):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
    def build_model(self):
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, self.num_classes)
        ).to(self.device)
    
    def fit(self, X, y, X_val=None, y_val=None, epochs=15, batch_size=32, verbose=0):
        if self.model is None:
            self.build_model()
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        # Validation tensors if provided
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.LongTensor(y_val).to(self.device)
        
        # Create DataLoader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for X_batch, y_batch in dataloader:
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == y_batch).sum().item()
                total += y_batch.size(0)
            
            train_loss = total_loss / len(dataloader)
            train_acc = correct / total
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validation
            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor).item()
                    _, val_predicted = torch.max(val_outputs.data, 1)
                    val_acc = (val_predicted == y_val_tensor).sum().item() / y_val_tensor.size(0)
                    self.val_losses.append(val_loss)
                    self.val_accs.append(val_acc)
                self.model.train()
            
            if verbose > 0 and (epoch + 1) % 3 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}, Loss: {train_loss:.4f}")
    
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1)
        return predictions.cpu().numpy()
    
    def predict_proba(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probas = torch.softmax(outputs, dim=1)
        return probas.cpu().numpy()
    
    def score(self, X, y):
        predictions = self.predict(X)
        return accuracy_score(y, predictions)

def prepare_data():
    """Load pre-processed data from .npy files"""
    print("\n" + "="*60)
    print("LOADING DATA FROM .NPY FILES")
    print("="*60 + "\n")
    
    data_dir = os.path.join(DATASET_DIR, 'dataset')
    
    # Check if .npy files exist
    train_images_path = os.path.join(data_dir, 'train_images.npy')
    train_labels_path = os.path.join(data_dir, 'train_labels.npy')
    val_images_path = os.path.join(data_dir, 'val_images.npy')
    val_labels_path = os.path.join(data_dir, 'val_labels.npy')
    class_names_path = os.path.join(data_dir, 'class_names.pkl')
    scaler_path = os.path.join(data_dir, 'scaler.pkl')
    
    if not all([os.path.exists(p) for p in [train_images_path, train_labels_path, val_images_path, val_labels_path]]):
        print("❌ Error: .npy files not found!")
        print(f"Expected location: {data_dir}")
        print("\nPlease run this first to generate the files:")
        print("  python prepare_dataset.py")
        print("\nThis is a one-time setup that takes 10-20 minutes.")
        exit(1)
    
    # Load data from .npy files using memory-mapping (safer for large files)
    print("Loading train_images.npy (memory-mapped)...", end='', flush=True)
    train_images = np.load(train_images_path, mmap_mode='r')
    print(f" ✓ ({train_images.shape})")
    
    print("Loading train_labels.npy...", end='', flush=True)
    train_labels = np.load(train_labels_path)
    print(f" ✓ ({train_labels.shape})")
    
    print("Loading val_images.npy (memory-mapped)...", end='', flush=True)
    val_images = np.load(val_images_path, mmap_mode='r')
    print(f" ✓ ({val_images.shape})")
    
    print("Loading val_labels.npy...", end='', flush=True)
    val_labels = np.load(val_labels_path)
    print(f" ✓ ({val_labels.shape})")
    
    # Load class names and scaler
    print("Loading class_names.pkl...", end='', flush=True)
    with open(class_names_path, 'rb') as f:
        class_names = pickle.load(f)
    print(f" ✓ ({len(class_names)} classes)")
    
    print("Loading scaler.pkl...", end='', flush=True)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print(" ✓")
    
    return train_images, train_labels, val_images, val_labels, class_names, scaler

def train_classical_models(train_images, train_labels, val_images, val_labels):
    """Train and evaluate all classical ML models"""
    print("\n" + "="*60)
    print("TRAINING CLASSICAL ML MODELS")
    print("="*60 + "\n")
    
    results = {}
    
    for model_name, model in CLASSICAL_MODELS.items():
        try:
            print(f"\nTraining {model_name}...")
            print("-" * 60)
            start_time = time.time()
            
            # Special handling for PyTorch neural networks
            if isinstance(model, (SimpleNN, DeepNN)):
                model.fit(train_images, train_labels, X_val=val_images, y_val=val_labels, 
                         epochs=20 if isinstance(model, SimpleNN) else 30, verbose=1)
            else:
                # Train classical ML model
                model.fit(train_images, train_labels)
            
            training_time = time.time() - start_time
            
            # Make predictions
            train_pred = model.predict(train_images)
            val_pred = model.predict(val_images)
            
            # Get probability predictions for AUC-ROC and probability plots
            try:
                val_proba = model.predict_proba(val_images)
                # For multi-class AUC-ROC, use 'ovr' (one-vs-rest)
                val_auc_roc = roc_auc_score(val_labels, val_proba, multi_class='ovr')
            except (AttributeError, ValueError):
                # If model doesn't have predict_proba, set AUC-ROC to None
                val_auc_roc = None
                val_proba = None
            
            # Calculate metrics
            train_accuracy = model.score(train_images, train_labels)
            val_accuracy = accuracy_score(val_labels, val_pred)
            
            results[model_name] = {
                'val_accuracy': val_accuracy,
                'val_auc_roc': val_auc_roc,
                'train_accuracy': train_accuracy,
                'training_time': training_time,
                'model': model,
                'val_pred': val_pred,
                'val_proba': val_proba,
                'train_losses': getattr(model, 'train_losses', None),
                'val_losses': getattr(model, 'val_losses', None),
                'train_accs': getattr(model, 'train_accs', None),
                'val_accs': getattr(model, 'val_accs', None)
            }
            
            print(f"✓ Training completed!")
            print(f"  Training Accuracy:   {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
            print(f"  Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
            if val_auc_roc is not None:
                print(f"  Validation AUC-ROC:  {val_auc_roc:.4f}")
            else:
                print(f"  Validation AUC-ROC:  N/A (model doesn't support predict_proba)")
            print(f"  Training Time:       {training_time:.2f} seconds")
            
            # Save model in separate file
            model_filename = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
            model_path = os.path.join(MODELS_DIR, f'model_{model_filename}.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"  Model saved: {model_path}")
            
        except Exception as e:
            print(f"✗ Error training {model_name}")
            print(f"  Error details: {str(e)}")
            results[model_name] = None
    
    return results

def compare_results(results):
    """Compare and visualize classical ML model results"""
    print(f"\n{'='*100}")
    print("CLASSICAL ML MODELS - VALIDATION METRICS SUMMARY")
    print(f"{'='*100}\n")
    
    # Create comparison list
    comparison = []
    for model_name, result in results.items():
        if result is not None:
            comparison.append({
                'Model': model_name,
                'Val Accuracy': result['val_accuracy'],
                'Val AUC-ROC': result['val_auc_roc'],
                'Train Accuracy': result['train_accuracy'],
                'Time (s)': result['training_time']
            })
    
    # Sort by validation accuracy
    comparison.sort(key=lambda x: x['Val Accuracy'], reverse=True)
    
    # Print comparison table
    if comparison:
        print(f"{'Rank':<6} {'Model':<25} {'Val Accuracy':<16} {'Val AUC-ROC':<16} {'Train Acc':<14} {'Time (s)':<10}")
        print("-" * 100)
        for rank, row in enumerate(comparison, 1):
            val_acc_str = f"{row['Val Accuracy']:.4f}"
            val_auc_str = f"{row['Val AUC-ROC']:.4f}" if row['Val AUC-ROC'] is not None else "N/A"
            train_acc_str = f"{row['Train Accuracy']:.4f}"
            print(f"{rank:<6} {row['Model']:<25} {val_acc_str:<16} {val_auc_str:<16} {train_acc_str:<14} {row['Time (s)']:>9.2f}s")
        
        # Print best model
        best_model = comparison[0]
        print(f"\n{'='*100}")
        print(f"🏆 BEST MODEL (by Accuracy): {best_model['Model']}")
        print(f"   Validation Accuracy: {best_model['Val Accuracy']:.4f} ({best_model['Val Accuracy']*100:.2f}%)")
        if best_model['Val AUC-ROC'] is not None:
            print(f"   Validation AUC-ROC:  {best_model['Val AUC-ROC']:.4f}")
        print(f"{'='*100}")
    
    # Plot comparison
    if comparison:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        models = [c['Model'] for c in comparison]
        val_accuracies = [c['Val Accuracy'] for c in comparison]
        val_auc_rocs = [c['Val AUC-ROC'] if c['Val AUC-ROC'] is not None else 0 for c in comparison]
        train_accuracies = [c['Train Accuracy'] for c in comparison]
        times = [c['Time (s)'] for c in comparison]
        
        # Validation Accuracy comparison
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        axes[0, 0].barh(models, val_accuracies, color=colors)
        axes[0, 0].set_xlabel('Validation Accuracy', fontsize=11)
        axes[0, 0].set_title('Validation Accuracy', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlim([0, 1])
        for i, (model, acc) in enumerate(zip(models, val_accuracies)):
            axes[0, 0].text(acc + 0.01, i, f'{acc:.4f}', va='center', fontsize=9)
        
        # Validation AUC-ROC comparison
        colors_auc = ['#e74c3c' if auc == 0 else '#2ecc71' for auc in val_auc_rocs]
        axes[0, 1].barh(models, val_auc_rocs, color=colors_auc, alpha=0.8)
        axes[0, 1].set_xlabel('AUC-ROC Score', fontsize=11)
        axes[0, 1].set_title('Validation AUC-ROC', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlim([0, 1])
        for i, (model, auc) in enumerate(zip(models, val_auc_rocs)):
            if auc > 0:
                axes[0, 1].text(auc + 0.01, i, f'{auc:.4f}', va='center', fontsize=9)
            else:
                axes[0, 1].text(0.01, i, 'N/A', va='center', fontsize=9, color='white')
        
        # Training vs Validation Accuracy
        x = np.arange(len(models))
        width = 0.35
        axes[1, 0].barh(x - width/2, train_accuracies, width, label='Train', color='#3498db', alpha=0.8)
        axes[1, 0].barh(x + width/2, val_accuracies, width, label='Validation', color='#2ecc71', alpha=0.8)
        axes[1, 0].set_yticks(x)
        axes[1, 0].set_yticklabels(models)
        axes[1, 0].set_xlabel('Accuracy', fontsize=11)
        axes[1, 0].set_title('Train vs Validation Accuracy', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].set_xlim([0, 1])
        
        # Training time comparison (log scale for better visualization)
        axes[1, 1].barh(models, times, color='#e74c3c', alpha=0.8)
        axes[1, 1].set_xlabel('Training Time (seconds)', fontsize=11)
        axes[1, 1].set_title('Training Time (Log Scale)', fontsize=12, fontweight='bold')
        axes[1, 1].set_xscale('log')
        for i, (model, time_val) in enumerate(zip(models, times)):
            axes[1, 1].text(time_val * 1.1, i, f'{time_val:.1f}s', va='center', fontsize=9)
        
        plt.tight_layout()
        plot_path = os.path.join(DATASET_DIR, 'classical_ml_comparison.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Comparison plot saved as '{plot_path}'")
        plt.show()

def load_and_test_model(model_name, test_images, test_labels):
    """
    Load a saved model and test it on new data
    
    Args:
        model_name: Name of the model (e.g., 'KNN_k=5', 'XGBoost')
        test_images: Test images (already preprocessed with scaler)
        test_labels: True labels for test images
    
    Returns:
        Test accuracy
    """
    model_path = os.path.join(MODELS_DIR, f'model_{model_name}.pkl')
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        test_accuracy = model.score(test_images, test_labels)
        predictions = model.predict(test_images)
        
        print(f"Model: {model_name}")
        print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        return test_accuracy, predictions
    
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        return None, None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

if __name__ == '__main__':
    print("="*60)
    print("CLASSICAL ML MODELS TEST (All 13 Models)")
    print("="*60)
    print(f"Dataset Location: {DATASET_DIR}")
    print(f"Models will be saved in: {MODELS_DIR}")
    print(f"Feature Input: Raw Flattened Pixels (150,528 features)")
    print(f"\n[!] IMPORTANT: Run 'prepare_dataset.py' first to generate .npy files")
    print(f"    This creates cached numpy files for 100x faster loading")
    print(f"\nModels to train: {len(CLASSICAL_MODELS)} + 2 PyTorch NNs = 15 total")
    print(f"Estimated time: 8-12 hours (after dataset preparation)")
    
    # Load data
    train_images, train_labels, val_images, val_labels, class_names, scaler = prepare_data()
    
    # Add PyTorch neural networks
    num_classes = len(class_names)
    input_dim = train_images.shape[1]
    CLASSICAL_MODELS['Simple NN (PyTorch)'] = SimpleNN(input_dim, num_classes)
    # CLASSICAL_MODELS['Deep NN (PyTorch)'] = DeepNN(input_dim, num_classes)
    
    print(f"\nNumber of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    
    # Train classical models
    results = train_classical_models(train_images, train_labels, val_images, val_labels)
    
    # Compare results
    compare_results(results)
    
    print(f"\n{'='*60}")
    print(f"✓ Classical ML Models Test Completed!")
    print(f"✓ All models saved in: {MODELS_DIR}")
    print(f"{'='*60}\n")
    
    # ============================================================
    # SAVE RESULTS TO FILE FOR LATER MULTI-MODEL PLOTS
    # ============================================================
    print("\n" + "="*60)
    print("SAVING RESULTS FOR LATER ANALYSIS")
    print("="*60)
    
    results_file = os.path.join(DATASET_DIR, 'model_results.pkl')
    
    # Load existing results if file exists, otherwise start fresh
    all_results = {}
    if os.path.exists(results_file):
        with open(results_file, 'rb') as f:
            all_results = pickle.load(f)
        print(f"\nLoading existing results from: {results_file}")
        print(f"  Previous models: {list(all_results.keys())}")
    
    # Merge new results with existing ones
    all_results.update(results)
    
    # Save accumulated results
    with open(results_file, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"\n✓ Results saved to: {results_file}")
    print(f"  Accumulated models: {list(all_results.keys())}")
    print(f"  Use this file to generate multi-model comparison plots later")
    
    # ============================================================
    # GENERATE SINGLE-MODEL VISUALIZATIONS
    # ============================================================
    print("\n" + "="*60)
    print("GENERATING SINGLE-MODEL VISUALIZATIONS")
    print("="*60)
    
    try:
        from visualization_plots import (
            plot_class_distribution,
            plot_sample_images_by_class,
            plot_confusion_matrix,
            plot_roc_curves,
            plot_precision_recall_curves,
            plot_learning_curves
        )
        
        plots_dir = os.path.join(DATASET_DIR, 'visualizations')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Get the only model results
        model_name = list(results.keys())[0]
        model_results = results[model_name]
        
        print(f"\nGenerating plots for: {model_name}")
        print("-" * 60)
        
        # 1. Class Distribution
        print("1. Generating class distribution plot...")
        plot_class_distribution(save_path=os.path.join(plots_dir, f'1_class_distribution_{model_name}.png'))
        
        # 2. Sample Images
        print("2. Generating sample images grid...")
        plot_sample_images_by_class(num_classes=12, images_per_class=3,
                                    save_path=os.path.join(plots_dir, f'2_sample_images_{model_name}.png'))
        
        # 3. Confusion Matrix
        print("3. Generating confusion matrix...")
        val_pred = model_results['val_pred']
        plot_confusion_matrix(val_labels, val_pred, class_names,
                             save_path=os.path.join(plots_dir, f'3_confusion_matrix_{model_name}.png'))
        
        # 4. ROC Curves (for top 6 classes)
        print("4. Generating ROC curves...")
        if model_results['val_proba'] is not None:
            plot_roc_curves(val_labels, model_results['val_proba'], class_names, top_classes=6,
                           save_path=os.path.join(plots_dir, f'4_roc_curves_{model_name}.png'))
        else:
            print("  ⚠ Skipping ROC curves (model doesn't support predict_proba)")
        
        # 5. Precision-Recall Curves
        print("5. Generating precision-recall curves...")
        if model_results['val_proba'] is not None:
            plot_precision_recall_curves(val_labels, model_results['val_proba'], class_names, top_classes=6,
                                        save_path=os.path.join(plots_dir, f'5_precision_recall_{model_name}.png'))
        else:
            print("  ⚠ Skipping precision-recall curves (model doesn't support predict_proba)")
        
        # 6. Learning Curves (for Neural Networks only)
        print("6. Generating learning curves...")
        if 'train_losses' in model_results and model_results['train_losses'] is not None:
            plot_learning_curves(model_results['train_losses'], model_results['val_losses'],
                                model_results['train_accs'], model_results['val_accs'],
                                save_path=os.path.join(plots_dir, f'6_learning_curves_{model_name}.png'))
        else:
            print("  ⚠ Skipping learning curves (not a neural network)")
        
        print(f"\n✓ Visualizations saved to: {plots_dir}")
        print("\nGenerated plots (for this model):")
        print(f"  1. class_distribution_{model_name}.png")
        print(f"  2. sample_images_{model_name}.png")
        print(f"  3. confusion_matrix_{model_name}.png")
        print(f"  4. roc_curves_{model_name}.png")
        print(f"  5. precision_recall_{model_name}.png")
        if 'train_losses' in model_results and model_results['train_losses'] is not None:
            print(f"  6. learning_curves_{model_name}.png")
        print("\nNote: Multi-model comparison plots (validation accuracy, AUC-ROC, training time)")
        print("      will be generated after all models are trained.")
        
    except ImportError as e:
        print(f"\n⚠ Visualization module not available: {e}")
        print("Make sure visualization_plots.py is in the same directory")
    except Exception as e:
        print(f"\n⚠ Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()
    
    # ============================================================
    # PRINT MODEL RESULTS SUMMARY
    # ============================================================
    print("\n" + "="*60)
    print("MODEL RESULTS SUMMARY")
    print("="*60)
    
    for model_name, model_data in results.items():
        print(f"\n{model_name}:")
        print(f"  Training Accuracy:   {model_data['train_accuracy']:.4f} ({model_data['train_accuracy']*100:.2f}%)")
        print(f"  Validation Accuracy: {model_data['val_accuracy']:.4f} ({model_data['val_accuracy']*100:.2f}%)")
        if model_data['val_auc_roc'] is not None:
            print(f"  Validation AUC-ROC:  {model_data['val_auc_roc']:.4f}")
        else:
            print(f"  Validation AUC-ROC:  N/A")
        print(f"  Training Time:       {model_data['training_time']:.2f} seconds")
    
    # Demonstrate how to test saved models
    print("\n" + "="*60)
    print("DEMONSTRATION: Loading and Testing Saved Models")
    print("="*60)
    print("\nYou can test saved models using the test_all_models() function")
    print("Or load individual models for prediction:")
    print("\nExample code:")
    print("-" * 60)
    print("""
# Load a specific model
import pickle
from sklearn.preprocessing import StandardScaler
import numpy as np
from PIL import Image

# Load scaler
with open('saved_models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load model
with open('saved_models/model_XGBoost.pkl', 'rb') as f:
    model = pickle.load(f)

# Load class names
with open('saved_models/class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

# Predict on a new image
img = Image.open('path_to_image.jpg').convert('RGB')
img = img.resize((224, 224))
img_array = np.array(img) / 255.0
img_flat = img_array.flatten().reshape(1, -1)
img_scaled = scaler.transform(img_flat)
prediction = model.predict(img_scaled)
predicted_class = class_names[prediction[0]]
print(f"Predicted class: {predicted_class}")
    """)