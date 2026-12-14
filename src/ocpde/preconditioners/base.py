from abc import ABC, abstractmethod

class Preconditioner(ABC):
    ''' Abstract base class for preconditioners for linear systems.

    ``solve`` applies an approximate inverse of the matrix given to
    ``set_matrix``, exact or not depending on the implementation.  A block
    solver of :class:`~ocpde.spacetime.BlkBidiagSweep` returns a per-matrix state
    from ``set_matrix`` and takes it back as ``solve(rhs, *state)``, so one
    instance serves every diagonal block.
    '''

    @abstractmethod
    def set_matrix(self, matrix, *args, **kwargs):
        ''' Set (or update) the matrix the preconditioner approximates '''
        raise NotImplementedError

    @abstractmethod
    def solve(self, rhs, *args, **kwargs):
        ''' Solve the preconditioner system for a given right-hand side '''
        raise NotImplementedError