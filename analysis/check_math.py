"""Deterministic checks of mathematical identities."""
import numpy as np
from itertools import product
rng=np.random.default_rng(10)
m,d=4,2;i,j=np.triu_indices(m,1)
E=rng.normal(size=(m,m)); E=(E+E.T)/2;np.fill_diagonal(E,0)
w=E[i,j];mu=rng.normal(size=(m,d));delta=rng.normal(size=(m,d))*.2
v=mu+np.array(list(product([-1,1],repeat=m)))[:,:,None]*rng.normal(size=(m,d));u=v-mu
z=lambda a:np.einsum('npd,npd->np',a[:,i],a[:,j])
q=z(u)@w;raw=z(v)@w;h=E@mu;c=np.einsum('pd,pd,p->',mu[i],mu[j],w)
np.testing.assert_allclose(raw-(v*h).sum((1,2))+c,q,atol=1e-12)
S=np.einsum('nmd,nme->mde',u,u)/len(u)
np.testing.assert_allclose(np.mean(q*q),np.sum(w*w*np.einsum('pab,pab->p',S[i],S[j])),atol=1e-12)
np.testing.assert_allclose(np.mean(raw*raw)-np.mean(q*q),np.einsum('md,mde,me->',h,S,h)+c*c,atol=1e-12)
k=E@delta;const=np.einsum('pd,pd,p->',delta[i],delta[j],w)
np.testing.assert_allclose(np.mean((z(u-delta)@w)**2)-np.mean(q*q),np.einsum('md,mde,me->',k,S,k)+const**2,atol=1e-12)
# exact profiled ridge objective with unpenalized intercept
n=20;A=rng.normal(size=(n,5));Z=rng.normal(size=(n,6));X=np.column_stack([np.ones(n),A]);lam=3.;P=np.diag([0]+[lam]*5);B=np.linalg.solve(X.T@X+P,X.T@Z);R=Z-X@B;e=rng.normal(size=6)
G=(R.T@R+B.T@P@B)/n
np.testing.assert_allclose(e@G@e,(np.linalg.norm(R@e)**2+lam*np.linalg.norm(B[1:]@e)**2)/n,atol=1e-12)
print('Algebra checks passed: fold, covariance, orthogonal gain, finite means, ridge.')
