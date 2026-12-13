# Method and source notes

The network definitions retain the model parameter names, initialization, and forward computations used in the reported experiments. The inference entry point checks checkpoint hashes before strict loading. The three included checkpoint files contain model tensors and training metadata.

The joint-training loader uses dataset-relative paths. The scheduling, augmentation, loss, and optimization functions retain the computations used in the joint-training experiment.

Established method components:

1. C. Guo et al., “Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement,” CVPR, 2020. DOI: 10.1109/CVPR42600.2020.00185.
2. L. Chen et al., “Simple Baselines for Image Restoration,” ECCV, 2022. DOI: 10.1007/978-3-031-20071-7_2.
3. E. Perez et al., “FiLM: Visual Reasoning with a General Conditioning Layer,” AAAI, 2018. DOI: 10.1609/aaai.v32i1.11671.

PyTorch, NumPy, OpenCV, and scikit-image are external dependencies and retain their respective licenses. Dataset images and third-party baseline implementations are distributed by their original providers. No additional license grant is made by this repository.
