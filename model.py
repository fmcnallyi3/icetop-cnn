# MODEL FILE
# Should only contain the method 'get_compiled_model()'

import importlib.util
import os
import config as cg

import tensorflow as tf

def get_compiled_model(input_shapes, model_name, model_design, prep, predictions):
    
    # Converts scalars to a shape of size 1
    input_shapes = {input_name: shape if shape else (1,) for input_name, shape in input_shapes.items()}

    # Create dictionary of input tensors
    inputs = {input_name: tf.keras.layers.Input(shape=shape, name=input_name) for input_name, shape in input_shapes.items()}

    # Import desired model architecture (check repo path, then condor sandbox CWD)
    icetop_dir = os.getenv("ICETOP_CNN_DIR") or os.path.dirname(os.path.abspath(__file__))
    arch_path = os.path.join(icetop_dir, "architectures", f"{model_design}.py")
    if not os.path.exists(arch_path):
        arch_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{model_design}.py")
    spec = importlib.util.spec_from_file_location(model_design, arch_path)
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)

    # Load desired model architecture
    outputs = arch.get_architecture(inputs, prep)

    # Create model
    model = tf.keras.models.Model(
        inputs=inputs,
        outputs=[outputs[name] for name in outputs if name in predictions],
        name=model_name
    )

    loss_functions = {
        'comp': tf.keras.losses.CategoricalCrossentropy(),
        'energy': tf.keras.losses.Huber(),
        'zenith': tf.keras.losses.Huber(),
        'azimuth': tf.keras.losses.Huber(),
        'y_over_x': tf.keras.losses.Huber(),
        'x_dir': tf.keras.losses.Huber(),
        'y_dir': tf.keras.losses.Huber(),
        'z_dir': tf.keras.losses.Huber()
    }
    metrics = {
        'comp': [tf.keras.metrics.CategoricalAccuracy()],
        'energy': [None],
        'zenith': [None],
        'azimuth': [None],
        'y_over_x': [None],
        'x_dir': [None],
        'y_dir': [None],
        'z_dir': [None]
    }
    model.compile( # Compile model
        optimizer=tf.keras.optimizers.Adam(learning_rate=cg.INITIAL_LR),
        loss={prediction: loss_functions[prediction] for prediction in predictions},
        metrics={prediction: metrics[prediction] for prediction in predictions}
    )
    model.summary()

    return model
