# Compatibility shim for gluonts >= 0.15, which removed ``gluonts.torch.modules.loss``.
#
# Lag-Llama imports ``DistributionLoss`` / ``NegativeLogLikelihood`` from that module,
# and ``lag-llama.ckpt`` pickles ``NegativeLogLikelihood`` under that module path, so we
# recreate the module (ported from gluonts 0.14.4) and register it in ``sys.modules``.

import sys
import types

try:
    from gluonts.torch.modules.loss import DistributionLoss, NegativeLogLikelihood
except ModuleNotFoundError:
    import torch
    from gluonts.core.component import validated

    class DistributionLoss:
        """
        A ``torch.nn.Module`` extensions that computes loss values by comparing a
        ``Distribution`` (prediction) to a ``Tensor`` (ground-truth).
        """

        def __call__(
            self, input: torch.distributions.Distribution, target: torch.Tensor
        ) -> torch.Tensor:
            raise NotImplementedError

    class NegativeLogLikelihood(DistributionLoss):
        """
        Compute the negative log likelihood loss.

        Parameters
        ----------
        beta: float in range (0, 1)
            beta parameter from the paper: "On the Pitfalls of Heteroscedastic
            Uncertainty Estimation with Probabilistic Neural Networks" by
            Seitzer et al. 2022
            https://openreview.net/forum?id=aPOpXlnV1T
        """

        @validated()
        def __init__(self, beta: float = 0.0):
            self.beta = beta

        def __call__(
            self, input: torch.distributions.Distribution, target: torch.Tensor
        ) -> torch.Tensor:
            nll = -input.log_prob(target)
            if self.beta > 0.0:
                variance = input.variance
                nll = nll * (variance.detach() ** self.beta)
            return nll

    class CRPS(DistributionLoss):
        def __call__(self, input, target: torch.Tensor) -> torch.Tensor:
            return input.crps(target)

    class QuantileLoss(DistributionLoss):
        def __call__(self, input, target: torch.Tensor) -> torch.Tensor:
            return input.quantile_loss(target)

    _loss_module = types.ModuleType("gluonts.torch.modules.loss")
    for _cls in (DistributionLoss, NegativeLogLikelihood, CRPS, QuantileLoss):
        _cls.__module__ = _loss_module.__name__
        setattr(_loss_module, _cls.__name__, _cls)
    sys.modules[_loss_module.__name__] = _loss_module

    import gluonts.torch.modules as _modules

    _modules.loss = _loss_module

__all__ = ["DistributionLoss", "NegativeLogLikelihood"]
