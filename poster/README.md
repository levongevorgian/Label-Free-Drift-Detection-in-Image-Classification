## Label-Free Drift Detection in Image Classification Using Feature-Space Statistics

This poster summarizes our research on detecting distribution shift in image classification models without using labels. Using pretrained CNN feature embeddings (ResNet-50 and EfficientNet-B0), we investigate whether feature-space drift metrics such as Kolmogorov–Smirnov (K-S) and Maximum Mean Discrepancy (MMD) can predict downstream model degradation under controlled corruptions and subgroup shifts.

*[Click to access the Poster](./poster.pdf)*

## References

[1] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.

[2] M. Tan and Q. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” in *Proceedings of the International Conference on Machine Learning (ICML)*, 2019, pp. 6105–6114.

[3] A. Krizhevsky, “Learning Multiple Layers of Features from Tiny Images,” University of Toronto, Technical Report, 2009.

[4] J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, and B. Ni, “MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis,” in *Proceedings of the IEEE International Symposium on Biomedical Imaging (ISBI)*, 2021.

[5] S. Sagawa, A. Koh, T. B. Hashimoto, and P. Liang, “Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization,” in *International Conference on Learning Representations (ICLR)*, 2020.

[6] A. Gretton, K. Borgwardt, M. Rasch, B. Schölkopf, and A. Smola, “A Kernel Two-Sample Test,” *Journal of Machine Learning Research*, vol. 13, pp. 723–773, 2012.

[7] F. J. Massey Jr., “The Kolmogorov–Smirnov Test for Goodness of Fit,” *Journal of the American Statistical Association*, vol. 46, no. 253, pp. 68–78, 1951.

[8] D. Hendrycks and T. Dietterich, “Benchmarking Neural Network Robustness to Common Corruptions and Perturbations,” in *International Conference on Learning Representations (ICLR)*, 2019.

[9] Y. LeCun, Y. Bengio, and G. Hinton, “Deep Learning,” *Nature*, vol. 521, no. 7553, pp. 436–444, 2015.

[10] T. Kohonen, “The Self-Organizing Map,” *Proceedings of the IEEE*, vol. 78, no. 9, pp. 1464–1480, 1990.
