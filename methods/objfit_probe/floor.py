import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
from tri import P
import numpy as np
def hit(n,uv,axis=1,val=0.0):
    K,R,t=P(n); C=-R.T@t; d=R.T@np.linalg.solve(K,[*uv,1.0]); return C+d*(val-C[axis])/d[axis]
if __name__=='__main__':
    for lab,n,uv,ax,val in [
     ('bean right edge','7282',(528,985),1,0.1),('bean front-right low','7282',(440,1150),1,0),('bean front low','7282',(330,1200),1,0),('bean left-front','7282',(110,1140),1,0),
     ('bean far right','7282',(500,860),1,0.2),('bean top','7282',(330,800),1,.6),
     ('bean R 7281','7281',(316,985),1,0.1),('bean front 7281','7281',(200,1095),1,0),('bean front-left 7281','7281',(100,1115),1,0),
     ('sack centre low 7282','7282',(300,1385),1,0),('sack right 7282','7282',(347,1290),1,.15),('sack 7283 low','7283',(1050,1070),1,0),('sack left 7283','7283',(968,935),1,.15),
     ('fan canopy','7281',(645,180),1,2.858),('fan hub','7281',(640,297),1,2.45),('fan tip L','7281',(512,355),1,2.47),('fan tip R','7281',(815,297),1,2.47),('fan tip T','7281',(588,118),1,2.47),
     ('door free','7283',(347,605),1,0),('door hinge','7283',(548,528),1,0),
     ('tripod foot 7285','7285',(1031,1066),1,0),('tripod foot 7280 L','7280',(985,965),1,0),('tripod foot 7280 R','7280',(1120,1035),1,0),
     ('beam bottom edge L','7281',(545,497),2,-1.75),('beam bottom edge 7280','7280',(560,212),2,-1.75),('beam bottom 7280 R','7280',(1150,40),2,-1.6),
     ('curtain rod L','7282',(238,72),0,-2.75),('curtain rod R','7282',(630,48),0,-2.75),('curtain bottom','7282',(440,725),0,-2.7),('window frame TL','7282',(222,125),0,-2.8),('window frame BR','7282',(600,825),0,-2.8),
     ('bottle base','7280',(948,1110),1,0),('bottle top','7281',(757,900),1,.28),
     ('side table corner','7285',(405,858),1,.74),('side table L','7285',(460,868),1,.74),('side table back','7285',(515,797),1,.74)]:
        print(f'{lab:26s}',n,hit(n,uv,ax,val).round(3))
