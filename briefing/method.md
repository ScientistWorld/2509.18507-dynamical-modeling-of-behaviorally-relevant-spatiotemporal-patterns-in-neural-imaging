## Key Contribution

SBIND is a neural-behavioral dynamical model for raw neural images. It models latent states as spatial feature maps, uses recurrent image dynamics to infer those states from neural image history, and separates behaviorally relevant latent dynamics from residual neural dynamics.

## Approach

The model has two sequential ConvRNN components. The first learns latent image states that decode behavior from neural images. Its behavior decoder is trained first, then its neural decoder is trained to reconstruct the portion of neural images captured by the behavior-relevant state. The second ConvRNN is then trained on residual neural images, using the current neural image and the first state, so the final neural prediction is the sum of behavior-relevant and residual neural predictions.

Each recurrent update applies a local convolution to the latent state and current encoded image, then applies patch self-attention over the latent feature map to capture global spatial dependencies. Neural prediction uses an L2 + L1 + gradient-difference image loss; continuous behavior uses MSE.

## Main Claims

The primary claim is that direct raw-image dynamical modeling with behavior-relevant/residual latent separation improves behavior decoding while preserving accurate neural image prediction. Secondary claims are that patch self-attention captures long-range spatial dependencies and that the same formulation handles continuous, categorical, and intermittently observed behavior.
