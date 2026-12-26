# minFlow

minFlow is an educational repository of minimal, self-contained PyTorch implementations of flow-based generative models. Each notebook focuses on a different training approach and uses 2D toy distributions, making the core ideas easy to explore without a large framework or specialized hardware.

An extension beyond 2D toy data is planned, i.e., a compact CIFAR example inspired by the minimal implementation of [minDiffusion](https://github.com/cloneofsimo/minDiffusion).

<table>
  <tr>
    <td align="center"><strong>Maximum likelihood</strong><br><img src="figures/cnf_maximum_likelihood.gif" alt="Maximum likelihood flow animation" width="300"></td>
    <td align="center"><strong>Flow matching</strong><br><img src="figures/cnf_flow_matching.gif" alt="Flow matching animation" width="300"></td>
    <td align="center"><strong>Rectified flow (Reflow)</strong><br><img src="figures/cnf_rectified_flow.gif" alt="Rectified flow animation" width="300"></td>
  </tr>
</table>


## Quick start

```bash
git clone https://github.com/farenga/minFlow.git
cd minFlow
pip install torch torchdiffeq numpy matplotlib jupyter
jupyter notebook
```

Both `cnf_flow_matching.ipynb`, and `cnf_rectified_flow.ipynb` rely on the same flow matching training, while the latter adds the reflow step. Both of them are simulation-free approaches. Instead,
`cnf_maximum_likelihood.ipynb` trains the same model by relying on backward ODE integration, so it is slower being a simulation-based approach.

## References

- **Maximum likelihood:** Chen et al., [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366) (2018).
- **Flow matching:** Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (2023).
- **Stochastic interpolants (related):** Albergo & Vanden-Eijnden, [Building Normalizing Flows with Stochastic Interpolants](https://arxiv.org/abs/2209.15571) (2023).
- **Rectified flow:** Liu et al., [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003) (2023).


**Main implementations:** [torchdiffeq](https://github.com/rtqichen/torchdiffeq), [flow_matching](https://github.com/facebookresearch/flow_matching), [RectifiedFlow](https://github.com/gnobitab/RectifiedFlow), [rectified-flow](https://github.com/lqiang67/rectified-flow), [stochastic-interpolants](https://github.com/malbergo/stochastic-interpolants).