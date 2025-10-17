import tensorflow as tf
import tensorflow_datasets as tfds

# Function to load EMNIST digits
def load_emnist(split):
    return tfds.load(
        'emnist/digits',             # correct dataset config
        split=split,                 # 'train' or 'test'
        as_supervised=True
    ).map(lambda x, y: (
        tf.reshape(tf.cast(x, tf.float32)/255, [-1]), 
        y
    )).batch(256)

# Load datasets
train_d = load_emnist('train')
test_d  = load_emnist('test')

# Build simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Compile & train
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(train_d, validation_data=test_d, epochs=10)
