import numpy as np
from tensorflow.keras.models import Sequential
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LambdaCallback
from sklearn.model_selection import train_test_split
from data import generate_image_dataset
import matplotlib as plt
RANDOM_SEED = 42

OUTPUT_EVERY_X_EPOCHS = 5

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

print_callback = LambdaCallback(
    on_epoch_end=lambda epoch, logs: 
    print(f"Epoch {epoch}, Loss: {logs['loss']:.4f}, Accuracy: {logs['accuracy']:.4f}") 
    if epoch % OUTPUT_EVERY_X_EPOCHS == 0 else None
)
# Create a Sequential model
model = Sequential()

# Input layer specified using the Input layer
model.add(Input(shape=(64,)))

X, y = generate_image_dataset()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

# First hidden Dense layer with 32 units and ReLU activation
model.add(Dense(32, activation='relu'))

#optional second hidden Dense layer with 16 units - added in task 7
model.add(Dense(16, activation='relu'))

#Output layer
model.add(Dense(3, activation='softmax'))

#compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

predictions = model.predict(X)
print("Final Predictions:\n", predictions)

#Evaluate the model to get loss and accuracy
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")
              
#Predict outputs on test set for visual inspection
predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)

#Helper function to Print each sample, its true label, predicted probabilities, and predicted class
for i in range(len(X_test)):
    print(f"  True Label: {y_test[i]}")
    print(f"  Predicted Probabilities: {predictions[i]}")
    print(f"  Predicted Class: {predicted_classes[i]}")




def plot_decision_boundary(model, X, y):
    xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
    grid = np.c_[xx.ravel(), yy.ravel()]
    predictions = np.argmax(model.predict(grid), axis=1)
    predictions = predictions.reshape(xx.shape)
    
    plt.contourf(xx, yy, predictions, alpha=0.3, cmap='coolwarm')
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k')
    plt.xlabel("Feature 1 (X)")
    plt.ylabel("Feature 2 (Y)")
    plt.title("Decision Boundary")
    plt.savefig('decision_boundary.png', bbox_inches='tight')
    plt.show()

plot_decision_boundary(model, X, y)