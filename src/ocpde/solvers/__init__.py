"""PDE-constrained optimal control solvers, resolved lazily by name."""

from .base import Solver
from .callback import Callback, CallbackList

__all__ = [
	"Solver",
	"Callback",
	"CallbackList",
	"SSNLinear",
	"SSNNonlinear",
	"InexactUzawaLinear",
	"InexactUzawaNonlinear",
	"ADMMLinear",
	"ADMMNonlinear",
	"ADMMSC",
	"CPLinear",
	"CPNonlinear",
	"MINRES",
	"NewtonLinear",
	"NewtonNonlinear",
	"MoreauYosida",
	"MYObjective",
	"build_regularized_problem",
	"ALM",
	"Lavrentiev",
	"CG",
	"GradientDescent",
	"NCG",
	"LBFGS",
]


def __getattr__(name: str):
	if name == "SSNLinear":
		from .ssn.solver import SSNLinear

		return SSNLinear
	if name == "SSNNonlinear":
		from .ssn_nonlinear import SSNNonlinear

		return SSNNonlinear
	if name == "InexactUzawaLinear":
		from .inuzawa import InexactUzawaLinear

		return InexactUzawaLinear
	if name == "InexactUzawaNonlinear":
		from .inuzawa_nonlinear import InexactUzawaNonlinear

		return InexactUzawaNonlinear
	if name == "ADMMLinear":
		from .admm import ADMMLinear

		return ADMMLinear
	if name == "ADMMNonlinear":
		from .admm_nonlinear import ADMMNonlinear

		return ADMMNonlinear
	if name == "ADMMSC":
		from .admm_sc import ADMMSC

		return ADMMSC
	if name == "CPLinear":
		from .cp import CPLinear

		return CPLinear
	if name == "CPNonlinear":
		from .cp_nonlinear import CPNonlinear

		return CPNonlinear
	if name == "MINRES":
		from .minres import MINRES

		return MINRES
	if name == "NewtonLinear":
		from .minres import NewtonLinear

		return NewtonLinear
	if name == "NewtonNonlinear":
		from .minres_nonlinear import NewtonNonlinear

		return NewtonNonlinear
	if name == "MoreauYosida":
		from .moreau_yosida import MoreauYosida

		return MoreauYosida
	if name == "MYObjective":
		from .moreau_yosida import MYObjective

		return MYObjective
	if name == "build_regularized_problem":
		from .moreau_yosida import build_regularized_problem

		return build_regularized_problem
	if name == "ALM":
		from .alm import ALM

		return ALM
	if name == "Lavrentiev":
		from .lavrentiev import Lavrentiev

		return Lavrentiev
	if name == "CG":
		from .cg import CG

		return CG
	if name == "GradientDescent":
		from .linesearch import GradientDescent

		return GradientDescent
	if name == "NCG":
		from .linesearch import NCG

		return NCG
	if name == "LBFGS":
		from .linesearch import LBFGS

		return LBFGS
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
