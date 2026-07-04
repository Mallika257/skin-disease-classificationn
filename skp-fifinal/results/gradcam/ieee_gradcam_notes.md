# IEEE EMBS Research Notes: Gradient-Weighted Class Activation Mapping (Grad-CAM) Explainability

## 1. What Grad-CAM Is
Gradient-weighted Class Activation Mapping (Grad-CAM) is an explainability technique that uses the gradients of any target concept (say, the logit/score for class $c$) flowing into the final convolutional layer of a deep neural network to produce a coarse localization map. This map highlights the discriminative regions in the input image that most strongly influence the model's diagnostic decision. 

Specifically, Grad-CAM computes the gradients of the score for class $c$, $y^c$, with respect to the feature map activations $A^k$ of the final convolutional layer:
$$\frac{\partial y^c}{\partial A^k}$$
These gradients are globally pooled to obtain the neuron importance weights $\alpha_k^c$:
$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i, j}^k}$$
where $Z$ is the height times width of the feature map. Finally, a weighted combination of forward activation maps is computed followed by a Rectified Linear Unit (ReLU) operation to generate the class-specific localization map:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$
The ReLU operation ensures that the heatmap only captures features that positively influence the target class, filtering out features that contribute to other categories.

## 2. Why Explainability Matters in Medical AI
Explainable AI (XAI) is a crucial requirement in clinical decision-support systems. Deep learning models are traditionally treated as "black boxes," mapping inputs to outputs without visible reasoning. In medicine, this lack of visibility is problematic because:
- **Safety and Reliability:** A model might achieve high validation accuracy by exploiting spurious correlation artifacts (e.g., hair, surgical markers, skin folds, or lighting variations) rather than learning actual pathological features (e.g., atypical pigment networks, blue-gray veils, or vascular structures). XAI exposes these failure modes.
- **Scientific Validation:** It allows researchers to confirm that the model's feature representation aligns with established dermatological criteria (like the ABCD rule or 7-point checklist).

## 3. Why Medical AI Requires Transparency
Medical AI models operate under strict ethical, legal, and clinical responsibilities. Transparency is essential to:
- **Regulatory Compliance:** General Data Protection Regulation (GDPR) and medical device regulations (e.g., FDA, CE-MDR) increasingly mandate a "right to explanation" for automated clinical decisions.
- **Liability and Accountability:** When a clinician uses an AI tool to assist in diagnosis, they remain legally responsible. They cannot accept a diagnosis without understanding the underlying reasoning.
- **Fairness and Bias Auditing:** Transparency helps detect whether a model performs differently across skin tones or demographic subsets due to bias in training distributions (such as the high proportion of fair skin in HAM10000).

## 4. Integration of Grad-CAM into MobileNetV3-Large
The integration into the trained MobileNetV3-Large model was implemented without retraining or modifying the core architecture. The pipeline:
1. **Model Analysis:** Recursively searches the model hierarchy to automatically locate the final convolutional layer (identified as `conv_1` within the nested `MobileNetV3Large` functional block).
2. **Submodel Construction:** Dynamically builds a sub-functional mapping that outputs both the target layer's activations and the model's final pre-softmax dense outputs.
3. **Gradient Backpropagation:** Leverages TensorFlow's `tf.GradientTape` to compute the exact partial derivatives of the top-predicted class score with respect to the `conv_1` feature maps during a forward pass.
4. **Spatial Blending:** Resizes the resulting 7x7 activation map to the original image dimensions using bilinear/bicubic interpolation, applies a JET colormap, and blends it at a 60% original / 40% heatmap ratio.

## 5. Supporting Clinician Trust
Grad-CAM heatmaps bridge the gap between deep learning and clinical reasoning:
- **Visual Verification:** Clinicians can immediately verify if the model is focusing on the lesion itself rather than normal skin, hair, or shadows.
- **Confidence Calibration:** If the model predicts melanoma with 90% confidence and the Grad-CAM highlights characteristic dermatoscopic regions (e.g., irregular borders, asymmetric structure), the clinician can trust the recommendation. If it highlights a ruler mark or a hair, the clinician knows to reject the prediction.
- **Clinical Training:** High-resolution heatmaps can serve as educational tools, illustrating which visual patterns the deep network associates with specific skin conditions.
