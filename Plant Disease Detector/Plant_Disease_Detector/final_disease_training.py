# Import necessary libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard
import os
from sklearn.utils import class_weight
import numpy as np

# Set the path to your dataset folder
data_dir = r'C:\Users\HP\Documents\plant-ai-venv\PlantVillage'  # Corrected dataset path

# Prepare Image Data Generators for Training and Validation
train_datagen = ImageDataGenerator(
    rescale=1./255,  # Normalize pixel values between 0 and 1
    validation_split=0.2  # Split the dataset: 80% training, 20% validation
)

# Load training data
train_data = train_datagen.flow_from_directory(
    r'C:\Users\HP\Documents\plant-ai-venv\train',
    target_size=(224, 224),  # Resize images to match MobileNetV2 input size
    batch_size=32,  # Reduced batch size to speed up training
    class_mode='categorical',  # Multi-class classification
    subset='training'  # Use the training subset
)

# Calculate class weights to handle class imbalance (if needed)
class_weights = class_weight.compute_class_weight(
    'balanced', 
    classes=np.unique(train_data.classes), 
    y=train_data.classes
)

# Convert class_weights to a dictionary
class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}

# Load validation data
val_data = train_datagen.flow_from_directory(
    r'C:\Users\HP\Documents\plant-ai-venv\valid',
    target_size=(224, 224),
    batch_size=64,  # Reduced batch size to speed up training
    class_mode='categorical',
    subset='validation'  # Use the validation subset
)

# Build the model using MobileNetV2 (Transfer Learning)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Unfreeze the base model to allow fine-tuning
base_model.trainable = True

# Optionally freeze the first few layers (they learn general features)
for layer in base_model.layers[:100]:
    layer.trainable = False

# Create the custom model
model = Sequential([
    base_model,  # Add the pre-trained MobileNetV2 base model
    GlobalAveragePooling2D(),  # Pooling layer to reduce dimensionality
    Dense(128, activation='relu'),  # Dense layer with 128 units
    Dense(train_data.num_classes, activation='softmax')  # Output layer with softmax for multi-class classification
])

# Compile the model
model.compile(optimizer=Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])

# Set up callbacks
checkpoint = ModelCheckpoint(
    'best_model.h5',  # Save the best model as 'best_model.h5'
    monitor='val_accuracy',  # Monitor validation accuracy
    save_best_only=True,  # Save only the best model
    mode='max',  # Save the model when validation accuracy is max
    verbose=1
)

early_stopping = EarlyStopping(
    monitor='val_loss',  # Monitor validation loss
    patience=3,  # Stop training after 3 epochs of no improvement
    restore_best_weights=True,  # Restore the best weights from the epoch with the lowest validation loss
    verbose=1
)

# TensorBoard callback for visualization (optional)
log_dir = "logs/fit/" + "plant_disease_model"
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

# Train the model with callbacks and class weights
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,  # Increase epochs for more training
    class_weight=class_weight_dict,  # Apply class weights to handle class imbalance
    callbacks=[checkpoint, early_stopping, tensorboard_callback]  # Added callbacks here
)

# Save the final trained model
model.save('plant_disease_model.h5')

# Optionally, print a summary of the model architecture
model.summary()

# Save the training history for later plotting (optional)
import pickle
with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)