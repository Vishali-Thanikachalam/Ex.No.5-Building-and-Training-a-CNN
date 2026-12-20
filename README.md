# Ex.No.5: Building and Training a CNN

## Aim
To build and train a Convolutional Neural Network (CNN) using TensorFlow/Keras to classify images from the CIFAR-10 dataset.

---
## Procedure

### Step 1: Import Libraries

- NumPy for numerical operations.
- Matplotlib for image visualization and plotting graphs.
- TensorFlow/Keras for building and training the CNN model.
- `to_categorical` for one-hot encoding.

```python
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.utils import to_categorical
```

### Step 2: Load CIFAR-10 Dataset

- Training Set: 50,000 images.
- Testing Set: 10,000 images.
- Image Size: 32 × 32 × 3.
- Number of Classes: 10.

```python
(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()
```

### Step 3: Preprocess Data

- Normalization converts pixel values from 0–255 to 0–1.
- One-hot encoding converts class labels into 10-dimensional vectors.
- Define the names of the ten image categories.

```python
X_train = X_train.astype('float32') / 255
X_test = X_test.astype('float32') / 255

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

classes = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
           'Dog', 'Frog', 'Horse', 'Ship', 'Truck']
```

### Step 4: Visualize Sample Images

- Display 16 sample images in a 4 × 4 grid.
- Label each image with its corresponding class name.

```python
plt.figure(figsize=(10, 10))

for i in range(16):
    plt.subplot(4, 4, i+1)
    plt.imshow(X_train[i])
    plt.xlabel(classes[np.argmax(y_train[i])])
    plt.xticks([])
    plt.yticks([])

plt.show()
```

### Step 5: Build the CNN Model

- Convolutional layers extract important features from images.
- ReLU introduces non-linearity into the model.
- MaxPooling reduces the spatial dimensions of feature maps.
- Dropout reduces overfitting.
- Flatten converts multidimensional feature maps into a one-dimensional vector.
- Dense layers perform classification.
- Softmax generates probability scores for the ten image classes.

```python
model = models.Sequential()
model.add(layers.Input(shape=(32, 32, 3)))

for filters in [32, 64, 128]:
    model.add(layers.Conv2D(filters, 3, activation='relu', padding='same'))
    model.add(layers.Conv2D(filters, 3, activation='relu', padding='same'))
    model.add(layers.MaxPooling2D(2))
    model.add(layers.Dropout(0.25))

model.add(layers.Flatten())
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(10, activation='softmax'))
```

### Step 6: Compile the Model

- Optimizer: Adam.
- Loss Function: Categorical Cross-Entropy.
- Evaluation Metric: Accuracy.
- `model.summary()` displays the CNN architecture and its parameters.

```python
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()
```

### Step 7: Train the Model

- Epochs: 30.
- Batch Size: 64.
- Validation Split: 20%.
- The history object stores training and validation accuracy and loss.

```python
history = model.fit(X_train, y_train,
                    epochs=30,
                    batch_size=64,
                    validation_split=0.2)
```

### Step 8: Plot Training History

- Plot training and validation accuracy.
- Plot training and validation loss.
- Analyze model performance and identify possible overfitting.

```python
plt.figure(figsize=(12, 5))

for i, metric in enumerate(['accuracy', 'loss']):
    plt.subplot(1, 2, i+1)
    plt.plot(history.history[metric], label='Training')
    plt.plot(history.history['val_' + metric], label='Validation')
    plt.title('Model ' + metric.capitalize())
    plt.xlabel('Epoch')
    plt.ylabel(metric.capitalize())
    plt.legend()

plt.show()
```

#### Graph Observations

**Model Accuracy Graph:**

- Training accuracy generally increases over the epochs.
- Validation accuracy improves and gradually stabilizes.
- The gap between training and validation accuracy indicates some overfitting.

**Model Loss Graph:**

- Training loss decreases as the model learns.
- Validation loss initially decreases and later fluctuates.
- The model demonstrates effective learning of image features.

### Step 9: Predict on Test Images

- Predict the classes of the first five test images.
- Convert the predicted probabilities into class labels using `argmax()`.
- Display each image with its actual and predicted class.

```python
predictions = model.predict(X_test[:5])

for i in range(5):
    actual = classes[np.argmax(y_test[i])]
    predicted = classes[np.argmax(predictions[i])]

    plt.imshow(X_test[i])
    plt.title(f"True: {actual} | Pred: {predicted}")
    plt.axis('off')
    plt.show()
```

---

## Output
<img width="822" height="802" alt="Screenshot 2026-12-21 012531" src="https://github.com/user-attachments/assets/16967fa2-39a9-41e5-80b4-2ec14e37a081" />
<img width="906" height="818" alt="Screenshot 2026-12-21 012541" src="https://github.com/user-attachments/assets/14b870fa-5324-437c-8de0-d5f92433c295" />
<img width="1001" height="533" alt="Screenshot 2026-12-21 012550" src="https://github.com/user-attachments/assets/64ea5503-b8ab-4b61-b54e-c3820d419349" />
<img width="433" height="783" alt="Screenshot 2026-12-21 012607" src="https://github.com/user-attachments/assets/7c6da11a-2a04-49b7-821f-75ca1f7451db" />
<img width="410" height="808" alt="Screenshot 2026-12-21 012600" src="https://github.com/user-attachments/assets/b027d8c0-859f-449f-8032-9f6f3ccc9148" />
<img width="392" height="400" alt="Screenshot 2026-12-21 012614" src="https://github.com/user-attachments/assets/cd684d06-e056-468c-8e7b-ca70a6d84ed3" />


OUTPUT LINK: https://colab.research.google.com/drive/1NQWQovt2MNGfX6lvkGvow9aVMIEJnCwR#scrollTo=b0icN9eH_-6M



---

## Result
Successfully implemented and trained a CNN to recognize objects across ten distinct categories using the CIFAR-10 dataset.
