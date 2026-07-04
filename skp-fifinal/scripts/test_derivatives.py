import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path

workspace_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(workspace_dir))
sys.path.insert(0, str(workspace_dir / "app"))

from predictor import load_skin_model, preprocess_image
from gradcam_utils import find_last_conv_layer

def main():
    model_path = workspace_dir / "models" / "skin15_best.keras"
    model = load_skin_model(str(model_path))
    
    csv_path = workspace_dir / "processed" / "validation.csv"
    import csv
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        row = next(reader)
        
    wsl_path = row["image_path"]
    win_path = wsl_path.replace("/mnt/d/", "D:/")
    img_path = Path(win_path)
    
    with open(img_path, "rb") as img_f:
        img_bytes = img_f.read()
        
    orig_rgb, prep_tensor = preprocess_image(img_bytes)
    
    search_model, conv_layer = find_last_conv_layer(model)
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name.lower()):
            base_model = layer
            break
            
    base_idx = model.layers.index(base_model)
    backbone_grad_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[conv_layer.output, base_model.output]
    )
    
    head_input = tf.keras.Input(shape=base_model.output_shape[1:])
    x = head_input
    for i in range(base_idx + 1, len(model.layers)):
        layer_obj = model.layers[i]
        if i == len(model.layers) - 1:
            dense_layer = tf.keras.layers.Dense(
                units=layer_obj.units,
                activation="linear",
                dtype="float32",
                name="head_predictions_logits"
            )
            x = dense_layer(x)
            dense_layer.set_weights(layer_obj.get_weights())
        else:
            if 'bn' in layer_obj.name.lower() or 'batch_normalization' in layer_obj.name.lower() or 'dropout' in layer_obj.name.lower():
                x = layer_obj(x, training=False)
            else:
                x = layer_obj(x)
    head_model = tf.keras.Model(inputs=head_input, outputs=x)
    
    inputs_to_backbone = prep_tensor
    for i in range(base_idx):
        layer_obj = model.layers[i]
        if not isinstance(layer_obj, tf.keras.layers.InputLayer):
            inputs_to_backbone = layer_obj(inputs_to_backbone)
            
    with tf.GradientTape() as d3_tape:
        with tf.GradientTape() as d2_tape:
            with tf.GradientTape() as d1_tape:
                conv_outputs, base_outputs = backbone_grad_model(inputs_to_backbone, training=False)
                d1_tape.watch(conv_outputs)
                predictions = head_model(base_outputs, training=False)
                class_channel = predictions[:, 10]
            grads_1 = d1_tape.gradient(class_channel, conv_outputs)
            d2_tape.watch(grads_1)
        grads_2 = d2_tape.gradient(grads_1, conv_outputs)
        d3_tape.watch(grads_2)
    grads_3 = d3_tape.gradient(grads_2, conv_outputs)
    
    g1 = tf.cast(grads_1[0], tf.float32)
    g2 = tf.cast(grads_2[0], tf.float32) if grads_2 is not None else tf.zeros_like(g1)
    g3 = tf.cast(grads_3[0], tf.float32) if grads_3 is not None else tf.zeros_like(g1)
    
    conv_outputs_0 = tf.cast(conv_outputs[0], tf.float32)
    
    spatial_sum = tf.reduce_sum(conv_outputs_0, axis=(0, 1))
    spatial_sum_broadcast = tf.reshape(spatial_sum, (1, 1, -1))
    
    alpha_num = g2
    alpha_denom = 2.0 * g2 + spatial_sum_broadcast * g3
    
    # Use float32 safe epsilon
    denom_sign = tf.where(tf.equal(alpha_denom, 0.0), 1.0, tf.sign(alpha_denom))
    alpha_denom_safe = tf.where(tf.abs(alpha_denom) < 1e-8, denom_sign * 1e-8, alpha_denom)
    alpha = alpha_num / alpha_denom_safe
    
    positive_grads = tf.maximum(g1, 0.0)
    weights = tf.reduce_sum(alpha * positive_grads, axis=(0, 1))
    
    heatmap = tf.reduce_sum(conv_outputs_0 * weights, axis=-1)
    
    print("spatial_sum has nan?", np.isnan(spatial_sum.numpy()).any())
    print("alpha_num has nan?", np.isnan(alpha_num.numpy()).any())
    print("alpha_denom has nan?", np.isnan(alpha_denom.numpy()).any())
    print("alpha has nan?", np.isnan(alpha.numpy()).any())
    print("positive_grads has nan?", np.isnan(positive_grads.numpy()).any())
    print("weights has nan?", np.isnan(weights.numpy()).any())
    print("conv_outputs_0 has nan?", np.isnan(conv_outputs_0.numpy()).any())
    print("heatmap has nan?", np.isnan(heatmap.numpy()).any())
    
    nan_indices = np.isnan(alpha.numpy())
    print("Num NaNs in alpha:", np.sum(nan_indices))
    if np.sum(nan_indices) > 0:
        print("alpha_num at NaNs:", alpha_num.numpy()[nan_indices][:10])
        print("alpha_denom at NaNs:", alpha_denom.numpy()[nan_indices][:10])
        print("alpha_denom_safe at NaNs:", alpha_denom_safe.numpy()[nan_indices][:10])
    
    print("spatial_sum min, max:", np.min(spatial_sum.numpy()), np.max(spatial_sum.numpy()))
    print("alpha_denom min, max:", np.min(alpha_denom.numpy()), np.max(alpha_denom.numpy()))
    print("alpha min, max:", np.min(alpha.numpy()), np.max(alpha.numpy()))
    print("weights min, max:", np.min(weights.numpy()), np.max(weights.numpy()))
    print("heatmap min, max:", np.min(heatmap.numpy()), np.max(heatmap.numpy()))

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
