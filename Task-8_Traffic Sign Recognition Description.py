# Muhammad Owais Raza Qadri
# Traffic Sign Recognition with 2D Visualization

# Import required libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.utils import to_categorical
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import ListedColormap

# Constants
IMG_SIZE = (32, 32)  # GTSRB images are 32x32 in pickle files
BATCH_SIZE = 64
EPOCHS = 15
NUM_CLASSES = 43  # GTSRB has 43 classes
NUM_VISUALIZATION_SAMPLES = 1000  # For t-SNE/PCA to avoid memory issues

# Use raw strings for Windows paths
base_dir = r"D:\Project Files\Python\Task-8_Traffic Sign Recognition Description"

# Load sign names from CSV
sign_names = pd.read_csv(os.path.join(base_dir, "signname.csv"))
class_names = sign_names['SignName'].tolist()

# Function to load pickle file
def load_pickle_file(file_path):
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    return data

# Load datasets
print("Loading datasets...")
train_data = load_pickle_file(os.path.join(base_dir, "train.p"))
test_data = load_pickle_file(os.path.join(base_dir, "test.p"))
valid_data = load_pickle_file(os.path.join(base_dir, "valid.p"))

# Extract features and labels
X_train, y_train = train_data['features'], train_data['labels']
X_test, y_test = test_data['features'], test_data['labels']
X_val, y_val = valid_data['features'], valid_data['labels']

# Resize images if necessary
if X_train.shape[1:3] != IMG_SIZE:
    print(f"Resizing images from {X_train.shape[1:3]} to {IMG_SIZE}...")
    X_train = tf.image.resize(X_train, IMG_SIZE).numpy()
    X_val = tf.image.resize(X_val, IMG_SIZE).numpy()
    X_test = tf.image.resize(X_test, IMG_SIZE).numpy()

# Normalize pixel values
X_train = X_train / 255.0
X_val = X_val / 255.0
X_test = X_test / 255.0

# Convert labels to one-hot encoding
y_train_onehot = to_categorical(y_train, NUM_CLASSES)
y_val_onehot = to_categorical(y_val, NUM_CLASSES)
y_test_onehot = to_categorical(y_test, NUM_CLASSES)

print("\nDataset Summary:")
print(f"Training data:   {X_train.shape} {y_train_onehot.shape}")
print(f"Validation data: {X_val.shape} {y_val_onehot.shape}")
print(f"Test data:       {X_test.shape} {y_test_onehot.shape}")

# ======================
# 2D Data Visualization
# ======================

# 1. Class Distribution
plt.figure(figsize=(15, 8))
sns.countplot(x=y_train)
plt.title('Training Data Class Distribution')
plt.xlabel('Class ID')
plt.ylabel('Count')
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'class_distribution.png'))
plt.show()

# 2. Sample Images from Each Class
plt.figure(figsize=(15, 15))
for class_id in range(NUM_CLASSES):
    class_indices = np.where(y_train == class_id)[0]
    if len(class_indices) > 0:
        sample_idx = class_indices[0]
        plt.subplot(7, 7, class_id+1)
        plt.imshow(X_train[sample_idx].astype('uint8'))
        plt.title(f"{class_id}: {class_names[class_id][:15]}", fontsize=8)
        plt.axis('off')
plt.suptitle('Sample Traffic Signs from Each Class', fontsize=16)
plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.savefig(os.path.join(base_dir, 'class_samples.png'))
plt.show()

# Step 2: Custom CNN Model
def create_custom_cnn():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Dropout(0.25),
        
        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Dropout(0.25),
        
        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Dropout(0.25),
        
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

print("\nBuilding Custom CNN Model...")
custom_cnn = create_custom_cnn()
custom_cnn.summary()

# Step 3: Training with Data Augmentation
train_datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=False  # Traffic signs shouldn't be flipped
)

# Train the model
print("\nTraining Custom CNN Model...")
history = custom_cnn.fit(
    train_datagen.flow(X_train, y_train_onehot, batch_size=BATCH_SIZE),
    steps_per_epoch=len(X_train) // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val_onehot)
)

# Plot training history
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'training_history.png'))
plt.show()

# Step 4: Evaluation
print("\nEvaluating Custom CNN Model...")
test_loss, test_acc = custom_cnn.evaluate(X_test, y_test_onehot)
print(f'\nCustom CNN Test Accuracy: {test_acc:.4f}')

# Confusion Matrix
y_pred = custom_cnn.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test_onehot, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(20, 20))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix - Custom CNN')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig(os.path.join(base_dir, 'confusion_matrix_custom.png'))
plt.show()

# Step 5: MobileNetV2 Transfer Learning
def create_mobilenet():
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    
    # Freeze base layers
    base_model.trainable = False
    
    # Add custom head
    model = Sequential([
        base_model,
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.0005),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

print("\nBuilding MobileNetV2 Model...")
mobilenet = create_mobilenet()
mobilenet.summary()

# Train MobileNet
print("\nTraining MobileNetV2 Model...")
history_mobilenet = mobilenet.fit(
    train_datagen.flow(X_train, y_train_onehot, batch_size=BATCH_SIZE),
    steps_per_epoch=len(X_train) // BATCH_SIZE,
    epochs=10,  # Fewer epochs for transfer learning
    validation_data=(X_val, y_val_onehot)
)

# Evaluate MobileNet
print("\nEvaluating MobileNetV2 Model...")
mobilenet_loss, mobilenet_acc = mobilenet.evaluate(X_test, y_test_onehot)
print(f'\nMobileNet Test Accuracy: {mobilenet_acc:.4f}')

# Step 6: Comparison Report
print("\n" + "="*50)
print("Model Comparison Report")
print("="*50)
print(f"Custom CNN Test Accuracy: {test_acc:.4f}")
print(f"MobileNetV2 Test Accuracy: {mobilenet_acc:.4f}")

# Generate classification reports
print("\nCustom CNN Classification Report:")
print(classification_report(y_true, y_pred_classes, target_names=class_names))

y_pred_mobilenet = mobilenet.predict(X_test)
y_pred_mobilenet_classes = np.argmax(y_pred_mobilenet, axis=1)
print("\nMobileNetV2 Classification Report:")
print(classification_report(y_true, y_pred_mobilenet_classes, target_names=class_names))

# Save models
custom_cnn.save(os.path.join(base_dir, 'traffic_sign_custom_cnn.h5'))
mobilenet.save(os.path.join(base_dir, 'traffic_sign_mobilenet.h5'))
print("\nModels saved successfully!")

# ==================================
# Advanced 2D Feature Visualization
# ==================================

def visualize_features(model, images, labels, class_names, title, method='tsne'):
    """
    Visualize features in 2D space using t-SNE or PCA
    """
    # Create feature extractor model
    feature_extractor = Model(inputs=model.input, 
                             outputs=model.layers[-2].output)  # Get layer before classification
    
    # Extract features
    features = feature_extractor.predict(images, verbose=0)
    
    # Reduce dimensionality
    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    else:  # pca
        reducer = PCA(n_components=2, random_state=42)
        
    reduced_features = reducer.fit_transform(features)
    
    # Create plot
    plt.figure(figsize=(15, 12))
    
    # Create a color map for classes
    cmap = plt.cm.get_cmap('nipy_spectral', NUM_CLASSES)
    
    # Scatter plot with class colors
    scatter = plt.scatter(
        reduced_features[:, 0], 
        reduced_features[:, 1], 
        c=labels, 
        cmap=cmap, 
        alpha=0.6,
        s=20
    )
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ticks=range(NUM_CLASSES))
    cbar.set_label('Class ID')
    cbar.set_ticklabels([f"{i}" for i in range(NUM_CLASSES)])
    
    # Add labels and title
    plt.title(f'{title} Feature Space ({method.upper()})', fontsize=16)
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    
    # Add sample images
    for class_id in np.unique(labels):
        # Get the center of the cluster
        class_indices = np.where(labels == class_id)[0]
        if len(class_indices) > 0:
            center = np.median(reduced_features[class_indices], axis=0)
            
            # Find an image close to the center
            distances = np.linalg.norm(reduced_features[class_indices] - center, axis=1)
            closest_idx = class_indices[np.argmin(distances)]
            
            # Add image annotation
            imagebox = OffsetImage(images[closest_idx].astype('uint8'), zoom=0.5)
            ab = AnnotationBbox(imagebox, center, frameon=False)
            plt.gca().add_artist(ab)
            
            # Add class name
            plt.text(center[0], center[1] + 3, f"{class_id}: {class_names[class_id][:15]}", 
                     fontsize=8, ha='center', color='darkred', weight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f'feature_space_{method}_{title.lower()}.png'))
    plt.show()

# Apply visualization to test set subset
sample_indices = np.random.choice(len(X_test), NUM_VISUALIZATION_SAMPLES, replace=False)
X_sample = X_test[sample_indices]
y_sample = y_test[sample_indices]

print("\nVisualizing Custom CNN Feature Space...")
visualize_features(custom_cnn, X_sample, y_sample, class_names, "Custom CNN", method='tsne')
visualize_features(custom_cnn, X_sample, y_sample, class_names, "Custom CNN", method='pca')

print("\nVisualizing MobileNetV2 Feature Space...")
visualize_features(mobilenet, X_sample, y_sample, class_names, "MobileNetV2", method='tsne')
visualize_features(mobilenet, X_sample, y_sample, class_names, "MobileNetV2", method='pca')

# Visualize predictions
def visualize_predictions(model, images, true_labels, class_names, num_samples=12):
    plt.figure(figsize=(15, 15))
    predictions = model.predict(images[:num_samples])
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(true_labels[:num_samples], axis=1)
    
    for i in range(num_samples):
        plt.subplot(4, 3, i+1)
        plt.imshow(images[i].astype('uint8'))
        color = 'green' if predicted_classes[i] == true_classes[i] else 'red'
        plt.title(f"True: {class_names[true_classes[i]]}\nPred: {class_names[predicted_classes[i]]}", 
                  fontsize=9, color=color)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, 'predictions_visualization.png'))
    plt.show()

print("\nVisualizing Custom CNN Predictions...")
visualize_predictions(custom_cnn, X_test, y_test_onehot, class_names)

print("\nVisualizing MobileNetV2 Predictions...")
visualize_predictions(mobilenet, X_test, y_test_onehot, class_names)

print("\nAll visualizations saved to:", base_dir)