from .cycles import cycle_terms
from .strain_basis import basis,extra
from pathlib import Path
import sys,json,numpy as np
from ase.calculators.calculator import Calculator,all_changes
def features(a):
    p,f,v,*_=basis(a);x,g,w=extra(a)
    return np.r_[p[:23],x,p[23:]],np.concatenate([f[:,:,:23],g,f[:,:,23:]],axis=2),np.concatenate([v[:,:,:23],w,v[:,:,23:]],axis=2)
def voigt(a):
    return a[[0,1,2,1,0,0],[0,1,2,2,2,1]]
class Calc(Calculator):
    implemented_properties=['energy','forces','stress']
    def __init__(self,c,**kw):
        super().__init__(**kw);self.c=np.asarray(c)
    def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        p,f,v=features(self.atoms)
        self.results={'energy':float(p@self.c),'forces':f@self.c,'stress':voigt(v@self.c)/self.atoms.get_volume()}
