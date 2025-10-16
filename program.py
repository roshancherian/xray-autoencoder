import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt


data_path = "Xray_Dataset/train"
datagen = ImageDataGenerator(rescale=1./255)
data = datagen.flow_from_directory(
    data_path,
    target_size=(128, 128),
    color_mode='grayscale',
    class_mode='input',
    batch_size=32,
    shuffle=True
)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128,128,1)),
    tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2DTranspose(16, 3, strides=2, activation='relu', padding='same'),
    tf.keras.layers.Conv2DTranspose(32, 3, strides=2, activation='relu', padding='same'),
    tf.keras.layers.Conv2D(1, 3, activation='sigmoid', padding='same')
])
model.compile(optimizer='adam', loss='mse')


model.fit(data, epochs=5)


imgs = next(iter(data))[0]
recon = model.predict(imgs)

plt.figure(figsize=(10, 4))
for i in range(5):
    # Original
    plt.subplot(2, 5, i+1)
    plt.imshow(imgs[i].reshape(128,128), cmap='gray')
    plt.axis('off')
    # Reconstructed
    plt.subplot(2, 5, i+6)
    plt.imshow(recon[i].reshape(128,128), cmap='gray')
    plt.axis('off')

plt.suptitle("Original (Top) vs Reconstructed (Bottom) X-rays")
plt.show()
