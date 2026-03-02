"""
Test Deep Learning CNN Models on Plant Disease Dataset
This script trains and evaluates multiple pre-trained transfer learning models
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import (
    MobileNetV2, ResNet50, DenseNet121, EfficientNetB0, 
    VGG16, Xception, InceptionV3, NASNetMobile
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.utils import class_weight

# Configuration
DATASET_DIR = r'd:\MLProject\Disease_Detector'
TRAIN_DIR = rf'{DATASET_DIR}\train'
VALID_DIR = rf'{DATASET_DIR}\valid'
TEST_DIR = rf'{DATASET_DIR}\test'
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20

# Define models to test
MODELS_CONFIG = {
    'MobileNetV2': {
        'base_model': MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        'freeze_layers': 100
    },
    'ResNet50': {
        'base_model': ResNet50(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        'freeze_layers': 100
    },
    'EfficientNetB0': {
        'base_model': EfficientNetB0(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        'freeze_layers': 150
    }
}

def prepare_data():
    """Load and prepare training and validation data"""
    datagen = ImageDataGenerator(rescale=1./255)
    
    train_data = datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    val_data = datagen.flow_from_directory(
        VALID_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    # Calculate class weights
    class_weights_dict = dict(enumerate(
        class_weight.compute_class_weight(
            'balanced',
            classes=np.unique(train_data.classes),
            y=train_data.classes
        )
    ))
    
    return train_data, val_data, class_weights_dict

def build_model(model_name, num_classes):
    """Build a model with specified base and custom top layers"""
    config = MODELS_CONFIG[model_name]
    base_model = config['base_model']
    freeze_layers = config['freeze_layers']
    
    # Freeze initial layers
    for layer in base_model.layers[:freeze_layers]:
        layer.trainable = False
    
    # Create model
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    return model

def train_model(model, model_name, train_data, val_data, class_weights):
    """Train a single model"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}...")
    print(f"{'='*60}")
    
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
    ]
    
    start_time = time.time()
    
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    return history, training_time

def evaluate_models():
    """Train and evaluate all deep learning models"""
    print("Preparing dataset...")
    train_data, val_data, class_weights = prepare_data()
    num_classes = train_data.num_classes
    
    results = {}
    
    for model_name in MODELS_CONFIG.keys():
        try:
            print(f"\n{'#'*60}")
            print(f"Building {model_name}...")
            
            # Build model
            model = build_model(model_name, num_classes)
            
            # Train model
            history, training_time = train_model(model, model_name, train_data, val_data, class_weights)
            
            # Get best metrics
            best_val_accuracy = max(history.history['val_accuracy'])
            best_val_loss = min(history.history['val_loss'])
            final_train_accuracy = history.history['accuracy'][-1]
            
            results[model_name] = {
                'val_accuracy': best_val_accuracy,
                'val_loss': best_val_loss,
                'train_accuracy': final_train_accuracy,
                'training_time': training_time,
                'epochs_trained': len(history.history['loss']),
                'history': history
            }
            
            print(f"\n{model_name} Results:")
            print(f"  - Best Val Accuracy: {best_val_accuracy:.4f}")
            print(f"  - Best Val Loss: {best_val_loss:.4f}")
            print(f"  - Final Train Accuracy: {final_train_accuracy:.4f}")
            print(f"  - Training Time: {training_time:.2f}s")
            print(f"  - Epochs Trained: {results[model_name]['epochs_trained']}")
            
            # Save model
            model.save(f'{DATASET_DIR}\\model_{model_name}.h5')
            print(f"  ✓ Model saved as 'model_{model_name}.h5'")
            
        except Exception as e:
            print(f"Error training {model_name}: {str(e)}")
            results[model_name] = None
    
    return results

def compare_results(results):
    """Compare and visualize results"""
    print(f"\n{'='*60}")
    print("DEEP LEARNING MODELS - COMPARISON SUMMARY")
    print(f"{'='*60}\n")
    
    # Create comparison dataframe
    comparison = []
    for model_name, result in results.items():
        if result is not None:
            comparison.append({
                'Model': model_name,
                'Val Accuracy': f"{result['val_accuracy']:.4f}",
                'Val Loss': f"{result['val_loss']:.4f}",
                'Train Accuracy': f"{result['train_accuracy']:.4f}",
                'Time (s)': f"{result['training_time']:.1f}",
                'Epochs': result['epochs_trained']
            })
    
    # Print comparison table
    if comparison:
        print(f"{'Model':<20} {'Val Accuracy':<15} {'Val Loss':<12} {'Train Acc':<12} {'Time':<10} {'Epochs':<8}")
        print("-" * 80)
        for row in comparison:
            print(f"{row['Model']:<20} {row['Val Accuracy']:<15} {row['Val Loss']:<12} "
                  f"{row['Train Accuracy']:<12} {row['Time (s)']:<10} {row['Epochs']:<8}")
    
    # Plot comparison
    if comparison:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        models = [r['Model'] for r in comparison]
        accuracies = [float(r['Val Accuracy']) for r in comparison]
        times = [float(r['Time (s)']) for r in comparison]
        
        axes[0].bar(models, accuracies, color='#3498db')
        axes[0].set_title('Validation Accuracy Comparison', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Accuracy')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].set_ylim([0, 1])
        
        axes[1].bar(models, times, color='#2ecc71')
        axes[1].set_title('Training Time Comparison', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Time (seconds)')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{DATASET_DIR}\\dl_models_comparison.png', dpi=100)
        print(f"\n✓ Comparison plot saved as 'dl_models_comparison.png'")
        plt.show()

if __name__ == '__main__':
    print("="*60)
    print("DEEP LEARNING CNN MODELS TEST")
    print("="*60)
    print(f"Dataset: {DATASET_DIR}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Max Epochs: {EPOCHS}")
    
    results = evaluate_models()
    compare_results(results)
    
    print(f"\n✓ Deep Learning Models Test Completed!")
