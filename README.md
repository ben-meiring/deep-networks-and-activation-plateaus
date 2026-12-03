# Deep networks, dynamical systems and activation plateaus

## 1 Mysterious phenomena in deep learning

A common way to interpret a neural network is as a computer program, with each layer performing a set of operations. During training the network develops circuits facilitating interactions between features to implement some algorithm. Some examples of this include induction circuits in two-layer transformers [[1](#ref-1)] and modular arithmetic circuits in single-layer transformers [[2](#ref-2)].

**What are the natural objects that networks use to implement these algorithms?**

Individual neurons can apparently encode meaningful concepts [[3](#ref-3), [4](#ref-4)]. Bau et al. identify neurons representing semantic objects and demonstrate their causal role through interventions. Features can also be encoded as directions in activation space, potentially in superposition. Evidence of this includes the toy models of Elhage et al. (2022) [[5](#ref-5)] and successful concept steering by Park et al. (2024) [[6](#ref-6)].

Another interesting candidate has recently emerged with the appearance of activation plateaus in the residual streams of LLMs [[7](#ref-7), [8](#ref-8)]. As shown in Fig. [1](#fig-activation-plateaus), one can find regions in the residual stream during inference whose output is robust to small perturbations of the activations. After a critical perturbation threshold is crossed, the model's prediction sharply changes.

While the algorithmic picture offers considerable explanatory power, several observations lie in tension with this description. Trained networks are often robust to removing layers [[9](#ref-9), [10](#ref-10)], and performance can increase for some tasks by repeating blocks of layers during inference [[11](#ref-11), [12](#ref-12)]. What kind of python code would compile (let alone be improved) after copy pasting parts of the code in the script?[^1]

My goal in this artefact is to illustrate how, when neural networks are sufficiently deep, a natural dynamical systems picture emerges that connects these seemingly disjoint phenomena.

<a name="fig-activation-plateaus"></a>

![Figure 1](figures/activation_plateau.png)

**Figure 1.** Activation plateaus in OLMo-7B at different stages of training (B denotes billions of tokens seen during training). Each panel shows a two-dimensional slice of activation space (parameterized by coordinates $`\alpha`$ and $`\beta`$), colored according to the similarity of the resulting final-layer activations to three reference activations. As training progresses, distinct regions emerge within which the output is largely insensitive to perturbations, separated by increasingly sharp boundaries. Taken from [[7](#ref-7)].

## 2 The deep limit of residual networks

Consider a residual network consisting of $`L`$ layers, with each layer updating the activations $`h_\ell\in\mathbb{R}^d`$ at layer $`\ell`$ according to

```math
h_{\ell+1}=h_\ell+\frac{1}{L}v_\ell(h_\ell),
\qquad\text{(1)}
```

where $`d`$ is the dimension of the residual stream and $`v_\ell\in\mathbb{R}^d`$ is the activation function.

Introducing a continuous depth coordinate $`s=\ell/L\in[0,1]`$, with $`\Delta s=1/L`$, we can rewrite this equation as

```math
\frac{h(s+\Delta s)-h(s)}{\Delta s}=v(h(s),s).
\qquad\text{(2)}
```

We recognize this as a forward Euler discretization of a differential equation. Assuming the velocity field admits a well-defined continuum limit[^2], taking $`L\to\infty`$ gives

<a name="eq-residual-flow"></a>

```math
\boxed{\frac{\partial h}{\partial s}=v(h,s).}
\qquad\text{(3)}
```

At inference we can think of the network as being described by a depth-dependent velocity field $`v:\mathbb{R}^d\times[0,1]\to\mathbb{R}^d`$, which pilots input samples $`h(s = 0)`$ to some output target at $`h(s = 1)`$. We have taken the dimension of the residual stream to be constant across layers, but this picture can be generalized. A Hamiltonian formulation of this system is also given in Appendix [A](#app-hamiltonian).

**The velocity field.**

For a residual block with a single hidden layer of width $`m`$, the velocity field typically takes the form

```math
v(h,s)=B(s) \, g \left(A(s)h+b(s) \right)+c(s),
\qquad\text{(4)}
```

for activation function $`g`$, where

```math
\begin{aligned}
A(s)&\in\mathbb{R}^{m\times d},&
b(s)&\in\mathbb{R}^{m}, &&\text{(5)} \\
B(s)&\in\mathbb{R}^{d\times m},&
c(s)&\in\mathbb{R}^{d}. &&\text{(6)}
\end{aligned}
```

It is important to distinguish the dimension $`d`$ of the residual stream from the number of hidden neurons $`m`$. Increasing $`m`$ does not increase the dimension of the space through which the activations evolve. Instead, increasing $`m`$ allows us to express increasingly intricate velocity fields within the activation space. In this sense, the number of neurons per layer encodes the spatial expressivity of the velocity field, while the weights determine the characteristic length scales over which it varies. This intuition holds when we use multiple hidden layers within the residual block.

## 3 $`K`$-classification problems

A natural setting in which to study the emergence of activation plateaus is a $`K`$-classification problem ($`K`$ being the number of classes). We train the residual network to transport each input towards its corresponding target by minimizing the loss

```math
\mathcal{L}=\frac{1}{2N}\sum_{i=1}^{N}
\|h_i(1)-T_{k_i}\|^2,
\qquad\text{(7)}
```

where $`k_i`$ denotes the class of sample $`i`$, and the target for each class is given by $`T_k\in\mathbb{R}^d`$.

**The crescent moon problem.**

We consider a two-dimensional classification problem consisting of two interlocking crescents, with 32 samples in each class. The targets are chosen to be $`T_\pm=(\pm 1.5,0)`$. We use a residual network of depth $`L=64`$, residual stream dimension $`d=2`$ and hidden width $`m=64`$. The weights are initialized according to[^3]

```math
A_{\ell,ab}\sim\mathcal{N}(0,\sigma^2/d)\,,
\qquad B_{\ell,ab}\sim\mathcal{N}(0,0.02^2\sigma^2)\,,
\qquad b_\ell=c_\ell=0\, , \qquad \sigma = 1 \, .
\qquad\text{(8)}
```

The network is trained using full-batch Adam with a learning rate of $`2.5\times10^{-4}`$, without weight decay. The results are shown in Fig. [2](#fig-crescent-training). Initially the network learns an approximately affine fit of the input distribution, before developing a non-linear decision boundary that correctly separates the two classes.

Interestingly, learning then continues to induce substantial changes in the inference trajectories long after perfect classification has been reached. Within-class activations become increasingly concentrated, while the transition between the two regions of activation space becomes increasingly sharp, replicating the effect of an activation plateau in our toy model. The training and test loss curve and an analysis of the plateau's sensitivity to perturbations, are contained in Appendix [B](#app-activation-stability).

<a name="fig-crescent-training"></a>

<p align="center">
  <img src="figures/strings_000000.png" width="24.5%" alt="Figure 2">
  <img src="figures/strings_000280.png" width="24.5%" alt="Figure 2">
  <img src="figures/strings_001000.png" width="24.5%" alt="Figure 2">
  <img src="figures/strings_120000.png" width="24.5%" alt="Figure 2">
</p>

![Figure 2](figures/activation_plateaus.png)

**Figure 2.** Evolution of the inference trajectories (top row) and corresponding decision boundaries in input space (bottom row) during training. From left to right: initialization, approximately affine fit, perfect classification of the training samples, and late-time contraction. The dashed line indicates an affine fit to the decision boundary. At late optimization times, the decision boundary becomes extremely sharp, indicating a signature of an activation plateau.

<a name="gif-inference-trajectories"></a>
<a name="gif-activation-plateaus"></a>

<p align="center">
  <img src="figures/crescent_training_smooth_faster.gif" width="48%" alt="Inference trajectories during training">
  <img src="figures/activation_plateaus_training.gif" width="48%" alt="Activation plateaus during training">
</p>

## 4 Explaining the late time contraction

The inference trajectories in Fig. [2](#fig-crescent-training) suggest that the earlier layers deform the input distribution to make the classes linearly separable, after which the later layers contract the activations towards their respective targets. This motivates approximating the latter part of the network as a deep linear residual network (DLRN) acting locally around each class target.

In Appendix [C](#app-linear-resnet), we consider a simpler problem in which a centered input distribution with arbitrary covariance $`\Sigma_0`$ is transported towards a common target at the origin. We consider a linear velocity field

```math
v(h,s,\tau)=U_s(\tau)h,
\qquad U_s\in\mathbb{R}^{d\times d}.
\qquad\text{(9)}
```

Initializing $`U_s(0) = I`$ and using gradient flow, we obtain the exact solution

```math
U_s(\tau)=-\frac{1}{2}\log(I+2\tau\Sigma_0).
\qquad\text{(10)}
```

The volume $`\mathcal{V}(s,\tau)`$ of an arbitrary region in activation space transported from the input to depth $`s`$ is then given by

```math
\boxed{
	\frac{\mathcal{V}(s,\tau)}{\mathcal{V}(0)}
	=\det(I+2\tau\Sigma_0)^{-s/2}.
}
\qquad\text{(11)}
```

The extreme contraction of the trajectories observed at late times can be understood as the cumulative effect of successive layers. Even a weak contraction at each layer is amplified through depth, if each layer contracts a volume by a factor $`q<1`$, then after $`\ell`$ layers the volume is reduced by a factor $`q^\ell`$. As training progresses, this effect appears more extreme.

## 5 Generalization

A striking feature of these contracting solutions is their potential effect on generalization. In Fig. [3](#fig-generalization), we construct a circle of radius $`r=0.03`$ around each target at $`s=1`$ and propagate these circles backwards through the network.

<a name="fig-generalization"></a>

<a name="gif-target-loops"></a>

![Figure 3](figures/backward_target_loops.gif)

**Figure 3.** Input-space preimages of disks of radius $`r=0.03`$ around each target (left), and the evolution of these regions through network depth (right).

By the time we reach the input layer, the enclosed volumes have increased by a factor of $`10^4`$. Every point within these regions is mapped to small circle of radius $`r`$ about the target, a significantly larger region than covered by our training set.

We can also notice how the contraction is relatively weak in the initial layers, becoming considerably stronger once the classes appear to be linearly separable. This motivates a picture of two distinct regimes through network depth: an initial regime in which the network deforms the input distribution to make the classes linearly separable, followed by a regime dominated by within-class contraction.

## 6 Discussion

We have seen signatures of activation plateaus in our simple $`K`$-classification problem (Fig. [2](#fig-crescent-training)). As training progresses, the network becomes increasingly insensitive to perturbations within each class, while the decision boundaries become increasingly sharp (Appendix [B](#app-activation-stability)).

The dynamical picture of computation that emerges here more closely resembles an iterative process than a sequence of distinct computational operations. From this perspective, it is less surprising that removing or repeating blocks of layers during inference need not disrupt the computation. We can not claim that all algorithms implemented by a deep network take this form, but in this toy example we can see it explicitly.

Preliminary experiments suggest that this picture persists as we vary the number of classes $`K`$ and the residual stream dimension $`d`$. It would be worthwhile to investigate this more systematically, particularly with larger/more complicated datasets. It may be the case that for larger $`d`$ the exponential growth of these volumes is significantly augmented.

An important weakness is that we have not yet made the connection between deep residual networks and deep transformers precise. We would also like to identify qualitative signatures in our toy models that we could potentially look for in realistic models, to motivate the idea that we really are looking at the same phenomenon.

As a final note on this project's contribution to AI safety, it is important to weigh the potential benefits of increased interpretability against the potential harm from advancing capabilities research. The pathways from understanding activation-space geometry to improved safety (steering, monitoring, detecting undesirable representations) seem clearer than those for improved capabilities.[^4] I expect the safety benefits of this kind research to outweigh its capability benefits, but my thoughts are still evolving on this topic and I'm open to discussion on this.

## Acknowledgements

I had really helpful discussions on this topic with Louis Jaburi, Max Hennick, Matthias Dellago, Brianna Grado-White, and Charles Renshaw-Whitman.

---
## Appendix

<a name="app-hamiltonian"></a>

## A Hamiltonian formulation and gradient flow

Consider a general residual velocity field $`v(h,s;\theta_s)`$, where $`\theta_s`$ denotes the trainable parameters at depth $`s`$. The loss is defined at the output boundary,

```math
\mathcal{L}=\frac{1}{N}\sum_{i=1}^N L_i(h_i(1)).
\qquad\text{(12)}
```

Introducing a canonical momentum $`p_i\in\mathbb{R}^d`$, we define the Hamiltonian

```math
\mathcal{H}_i=p_i^T v(h_i,s;\theta_s).
\qquad\text{(13)}
```

Hamilton's equations are then

<a name="eq-hamilton"></a>

```math
\boxed{
	\partial_s h_i=\frac{\partial\mathcal{H}_i}{\partial p_i}=v,
	\qquad
	\partial_s p_i=-\frac{\partial\mathcal{H}_i}{\partial h_i}
	=-(D_h v)^T p_i,
}
\qquad\text{(14)}
```

with boundary conditions

```math
h_i(0)=x_i,\qquad
p_i(1)=-\nabla_h L_i(h_i(1)).
\qquad\text{(15)}
```

The canonical momentum describes the negative sensitivity of the endpoint loss to perturbations of the activation at depth $`s`$.

Consider a perturbation of the parameters $`\theta_s\to\theta_s+\delta\theta_s`$. The corresponding perturbation of the inference trajectory satisfies

```math
\partial_s\delta h_i
=D_h v\,\delta h_i+D_\theta v\,\delta\theta_s,
\qquad\text{(16)}
```

where $`D_h v`$ and $`D_\theta v`$ are the Jacobians of the velocity field with respect to the activations and parameters, respectively.

Using Eq. [(14)](#eq-hamilton), we find

```math
\begin{aligned}
\partial_s(p_i^T\delta h_i)
&=(\partial_s p_i)^T\delta h_i
+p_i^T\partial_s\delta h_i &&\text{(17)} \\
&=p_i^T D_\theta v\,\delta\theta_s. &&\text{(18)}
\end{aligned}
```

Integrating over depth and using the boundary conditions gives

```math
\delta\mathcal{L}
=-\langle p_i(1)^T\delta h_i(1)\rangle_i
=-\int_0^1 ds\,
\left\langle p_i^T D_\theta v\right\rangle_i
\delta\theta_s,
\qquad\text{(19)}
```

where angular brackets denote an average over the training samples.

Introducing a continuous training time $`\tau`$, Euclidean gradient flow on the independently trainable parameter fields then gives

<a name="eq-gradient-flow"></a>

```math
\boxed{
	\partial_\tau\theta_s
	=-\frac{\delta\mathcal{L}}{\delta\theta_s}
	=\left\langle(D_\theta v)^T p_i\right\rangle_i.
}
\qquad\text{(20)}
```

<a name="app-activation-stability"></a>

## B Decision boundary sharpness and activation stability

To quantify the emergence of activation plateaus, we define the sensitivity of the output to perturbations of the input as

```math
S(x,\tau)=\frac{1}{3}\|\nabla_x h_1(1;x,\tau)\|,
\qquad\text{(21)}
```

where the factor of $`3`$ normalizes by the separation between the two class targets.

We compute the average sensitivity along the decision boundary $`\Gamma(\tau)=\{x:h_1(1;x,\tau)=0\}`$, restricted to the plotted domain, and at the training samples, respectively,

```math
S_{\mathrm{boundary}}(\tau)
=\frac{\int_{\Gamma(\tau)} S(x,\tau)\,d\ell}
{\int_{\Gamma(\tau)}d\ell},
\qquad
S_{\mathrm{samples}}(\tau)
=\frac{1}{N}\sum_{i=1}^{N}S(x_i,\tau).
\qquad\text{(22)}
```

<a name="fig-learning-curves"></a>

![Figure 4](figures/learning_curves.png)

**Figure 4.** Training and test loss (left), and the mean sensitivity to infinitesimal perturbations along the decision boundary and at the training samples (right). The dotted vertical line indicates when perfect classification of the training samples is first achieved.

The decision boundary continues to sharpen long after perfect classification has been achieved, while the output becomes increasingly insensitive to perturbations around the training samples. This test loss is not a reliable measure of generalization here, since it's dominated by a handful of misclassifications while our training loss is perfectly classified. A better estimate of generalization error could be found by estimating volume of the possible input space that is correctly classified, or choosing a training distribution where the training points overlap.

<a name="app-linear-resnet"></a>

## C Exact solution of the deep linear residual network

Consider a deep linear residual network (DLRN) with velocity field

```math
v(h,s,\tau)=U_s(\tau)h,
\qquad U_s\in\mathbb{R}^{d\times d},
\qquad\text{(23)}
```

where $`U_s`$ is trained directly using gradient flow without weight decay. We consider $`N`$ input samples $`x_i\in\mathbb{R}^d`$ with zero mean and arbitrary covariance $`\Sigma_0`$. All samples are assigned a common target at the origin.

The inference trajectories and canonical momenta satisfy

```math
\partial_s h_i=U_sh_i,\qquad
\partial_s p_i=-U_s^Tp_i,
\qquad\text{(24)}
```

with boundary conditions

```math
h_i(0,\tau)=x_i,\qquad
p_i(1,\tau)=-\nabla_{h_i(1)}L_i=-h_i(1,\tau).
\qquad\text{(25)}
```

Since the distribution remains centered throughout the network, we can express the covariance and loss as

```math
\Sigma_s(\tau)=\langle h_i(s,\tau)h_i(s,\tau)^T\rangle_i,
\qquad
\mathcal{L}(\tau)=\frac{1}{2}\mathrm{Tr}\,\Sigma_1(\tau).
\qquad\text{(26)}
```

Define the downstream sensitivity matrix

```math
M_s=\frac{\partial h_i(1)}{\partial h_i(s)},
\qquad \partial_s M_s=-M_sU_s,\qquad M_1=I.
\qquad\text{(27)}
```

It follows that

```math
h_i(1)=M_sh_i(s),\qquad
p_i(s)=M_s^Tp_i(1)=-M_s^TM_sh_i(s).
\qquad\text{(28)}
```

The gradient flow equation becomes

```math
\partial_\tau U_s
=\langle p_i h_i^T\rangle_i
=-M_s^TM_s\Sigma_s.
\qquad\text{(29)}
```

For identity initialization, $`U_s(0)=0`$, consider the ansatz that $`U_s(\tau)=U(\tau)`$ is independent of depth, symmetric, and commutes with $`\Sigma_0`$. We then have

```math
h_i(s)=e^{sU}x_i,\qquad
M_s=e^{(1-s)U},\qquad
\Sigma_s=e^{2sU}\Sigma_0.
\qquad\text{(30)}
```

The gradient flow equation reduces to

```math
\partial_\tau U=-e^{2U}\Sigma_0,
\qquad\text{(31)}
```

which preserves the properties of our ansatz. Since $`U`$ and $`\partial_\tau U`$ commute, we have

```math
\partial_\tau e^{-2U}=2\Sigma_0,
\qquad\text{(32)}
```

which integrates to

```math
\boxed{U(\tau)=-\frac{1}{2}\log(I+2\tau\Sigma_0).}
\qquad\text{(33)}
```

The inference trajectories and covariance are therefore given by

```math
\begin{aligned}
h_i(s,\tau)&=(I+2\tau\Sigma_0)^{-s/2}x_i, &&\text{(34)} \\
\Sigma_s(\tau)&=\Sigma_0(I+2\tau\Sigma_0)^{-s}. &&\text{(35)}
\end{aligned}
```

Consider a region $`\Omega_{s_0}`$ of fixed volume in activation space at some reference depth $`s_0`$. Let $`\Omega_s(\tau)`$ denote the region obtained by transporting it through the network. We define its volume as

```math
\mathcal{V}(s,\tau)=\int_{\Omega_s(\tau)}d^dh.
\qquad\text{(36)}
```

From our solution, the transformation between depths $`s_0`$ and $`s`$ is given by

```math
h(s,\tau)=(I+2\tau\Sigma_0)^{-(s-s_0)/2}h(s_0,\tau).
\qquad\text{(37)}
```

Taking the determinant of this transformation gives

<a name="eq-linear-volume-profile"></a>

```math
\boxed{
	\frac{\mathcal{V}(s,\tau)}{\mathcal{V}(s_0)}
	=\det(I+2\tau\Sigma_0)^{-(s-s_0)/2}.
}
\qquad\text{(38)}
```

Setting $`s_0=0`$ or $`s_0=1`$ gives the volume profile for a region propagated forwards from the input or backwards from the output, respectively.


## References

<a name="ref-1"></a>

[1] C. Olsson et al., *In-context Learning and Induction Heads*, 2022. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895).

<a name="ref-2"></a>

[2] N. Nanda et al., *Progress measures for grokking via mechanistic interpretability*, ICLR, 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217).

<a name="ref-3"></a>

[3] D. Bau et al., *Network Dissection: Quantifying Interpretability of Deep Visual Representations*, CVPR, 2017. [arXiv:1704.05796](https://arxiv.org/abs/1704.05796).

<a name="ref-4"></a>

[4] D. Bau et al., *Understanding the Role of Individual Units in a Deep Neural Network*, PNAS, 2020. [arXiv:2009.05041](https://arxiv.org/abs/2009.05041).

<a name="ref-5"></a>

[5] N. Elhage et al., *Toy Models of Superposition*, 2022. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).

<a name="ref-6"></a>

[6] K. Park, Y. J. Choe, and V. Veitch, *The Linear Representation Hypothesis and the Geometry of Large Language Models*, ICML, 2024. [arXiv:2311.03658](https://arxiv.org/abs/2311.03658).

<a name="ref-7"></a>

[7] J. Janiak et al., *Characterizing stable regions in the residual stream of LLMs*, 2024. [arXiv:2409.17113](https://arxiv.org/abs/2409.17113).

<a name="ref-8"></a>

[8] M. Shinkle and StefanHex, *Activation Plateaus: Where and How They Emerge*, LessWrong, 2025. [Blog post](https://www.lesswrong.com/posts/WMfSbt7AAcJdHzysB/activation-plateaus-where-and-how-they-emerge).

<a name="ref-9"></a>

[9] A. Gromov et al., *The Unreasonable Ineffectiveness of the Deeper Layers*, ICLR, 2025. [arXiv:2403.17887](https://arxiv.org/abs/2403.17887).

<a name="ref-10"></a>

[10] X. Men et al., *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect*, 2024. [arXiv:2403.03853](https://arxiv.org/abs/2403.03853).

<a name="ref-11"></a>

[11] S. Jastrzębski et al., *Residual Connections Encourage Iterative Inference*, ICLR, 2018. [arXiv:1710.04773](https://arxiv.org/abs/1710.04773).

<a name="ref-12"></a>

[12] J. Lys et al., *Inner Loop Inference for Pretrained Transformers: Unlocking Latent Capabilities Without Training*, 2026. [arXiv:2602.14759](https://arxiv.org/abs/2602.14759).

[^1]: This may in fact be a clue, as to what *kind* of program could be implemented here.

[^2]: This isn't strictly really necessary for us. This assumption only guarantees that $`v`$ is continuous.

[^3]: We find similar qualitative behaviour with different choices of initialization. Initializing $`A_{\ell,ab}`$ smaller gives us a more well defined affine regime during training, as the activation patterns take some time to become non-degenerate. Larger $`B_{\ell,ab}`$ initialization makes the velocity field look less smooth, but the same late time solution is found.

[^4]: Activation steering is dual-use but a relatively blunt instrument. We might struggle to improve performance on tasks where models are already strong (such as reasoning), while benefiting considerably in areas where we currently have limited control over model behaviour.

---

[Experiment data, model checkpoints and training code](experiment/README.md)
