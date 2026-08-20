'''
The following is the full script that I handed in to my supervisor
alongside my undergraduate dissertation in 2022. It was my first
"major" coding project. I have left the comments to my supervisor
in for posterity.
Daniel Jervis, 2026-08-15
'''

#Code used for double pendulum report.
#I originally had this all spread out across ten documents,
#but I've combined them into one to hand in.
#I excluded most repeated parts and other failed
#coding attempts. Please let me know if I've accidentally
#missed something.

#Please excuse the mess, I was fiddling around
#with all of this right up to the deadline.
#%%
#lagrangian and phase subspaces
import numpy as np
import sympy as smp
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from matplotlib import animation

t, g = smp.symbols('t g')
m1, m2 = smp.symbols('m1 m2')
L1, L2 = smp.symbols('L1, L2')

the1, the2 = smp.symbols(r'\theta_1, \theta_2', cls=smp.Function)

the1 = the1(t)
the2 = the2(t)

the1_d = smp.diff(the1, t)
the2_d = smp.diff(the2, t)
the1_dd = smp.diff(the1_d, t)
the2_dd = smp.diff(the2_d, t)

x1 = L1*smp.sin(the1)
y1 = -L1*smp.cos(the1)
x2 = L1*smp.sin(the1)+L2*smp.sin(the2)
y2 = -L1*smp.cos(the1)-L2*smp.cos(the2)

# Kinetic
T1 = 1/2 * m1 * (smp.diff(x1, t)**2 + smp.diff(y1, t)**2)
T2 = 1/2 * m2 * (smp.diff(x2, t)**2 + smp.diff(y2, t)**2)
T = T1+T2
# Potential
V1 = m1*g*y1
V2 = m2*g*y2
V = V1 + V2
# Lagrangian
L = T-V

LE1 = smp.diff(L, the1) - smp.diff(smp.diff(L, the1_d), t).simplify()
LE2 = smp.diff(L, the2) - smp.diff(smp.diff(L, the2_d), t).simplify()

LE1
LE2

sols = smp.solve([LE1, LE2], (the1_dd, the2_dd),
                simplify=False, rational=False)

dz1dt_f = smp.lambdify((t,g,m1,m2,L1,L2,the1,the2,the1_d,the2_d), sols[the1_dd])
dz2dt_f = smp.lambdify((t,g,m1,m2,L1,L2,the1,the2,the1_d,the2_d), sols[the2_dd])
dthe1dt_f = smp.lambdify(the1_d, the1_d)
dthe2dt_f = smp.lambdify(the2_d, the2_d)

def dSdt(S, t, g, m1, m2, L1, L2):
    the1, z1, the2, z2 = S
    return [
        dthe1dt_f(z1),
        dz1dt_f(t, g, m1, m2, L1, L2, the1, the2, z1, z2),
        dthe2dt_f(z2),
        dz2dt_f(t, g, m1, m2, L1, L2, the1, the2, z1, z2),
    ]

t = np.linspace(0, 40, 1001)
g = 9.81
m1=1
m2=1
L1 = 1
L2 = 1
L3 = L1 + L2
ans1 = odeint(dSdt, y0=[1, -1, 2, 2], t=t, args=(g,m1,m2,L1,L2))

the1 = ans1.T[0]
the1d = ans1.T[1]
the2 = ans1.T[2]
the2d = ans1.T[3]

the1_mod = ((the1%(2*np.pi))+np.pi)%(2*np.pi)-np.pi

def sing_pend(y, t, g, L3):
    theta_s, theta_sd = y
    dydt = [theta_sd, - (g/L3)*np.sin(theta_s)]
    return dydt

ans2 = odeint(sing_pend, y0=[0.5, 0], t=t, args=(g, L3))

thes = ans2.T[0]

the10 = ans1.T[0][0]
thed10 = ans1.T[1][0]
the20 = ans1.T[2][0]
thed20 = ans1.T[3][0]

plt.scatter(the1, the1d, s=5, label='Double Pendulum')
#plt.plot(t, thes, linestyle='dashed', label='Single Pendulum')
plt.xlabel(r'$\theta_1$', size=18)
plt.ylabel(r'$\dot{\theta}_1$', rotation=0, size=18) #REMEMBER THESE ARE THETA_1 AND THETA_1D
#plt.legend(loc='best')
plt.title(f'$m_1$={m1}, $m_2$={m2}, $l_1$={L1}, $l_2$={L2} \n Initial Conditions={the10, thed10, the20, thed20}')

#%%
#angle-action variable stuff
import numpy as np
import sympy as smp
from sympy import *
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from matplotlib import animation
from sympy.physics.mechanics import *
from sympy.physics.mechanics import dynamicsymbols, init_vprinting

init_vprinting()

t, g = smp.symbols('t g')
m1, m2 = smp.symbols('m1 m2')
L1, L2 = smp.symbols('L1, L2')

p1, p2 = smp.symbols('p1 p2', cls=smp.Function)
the1, the2 = smp.symbols(r'\theta_1, \theta_2', cls=smp.Function)

the1 = the1(t)
the2 = the2(t)
p1 = p1(t)
p2 = p2(t)

the1_d = smp.diff(the1, t)
the2_d = smp.diff(the2, t)
the1_dd = smp.diff(the1_d, t)
the2_dd = smp.diff(the2_d, t)

x1 = L1*smp.sin(the1)
y1 = -L1*smp.cos(the1)
x2 = L1*smp.sin(the1)+L2*smp.sin(the2)
y2 = -L1*smp.cos(the1)-L2*smp.cos(the2)

#Hamiltonian
H = (m2*L2**2*p1**2+(m1+m2)*L1**2*p2**2-2*m2*L1*L2*p1*p2*smp.cos(the1-the2))/(2*m2*L1**2*L2**2*(m1+m2*(smp.sin(the1-the2))**2)) - ((m1-m2)*g*L1*smp.cos(the1)) - (m2*g*L2*smp.cos(the2))

#sinx ~ x, cosx ~1-x^2/2

Test1 = (H.subs(smp.cos(the2), (1 - (the2**2)/2))).subs(smp.cos(the1), (1 - (the1**2)/2))

newcos = expand((1 - (the1-the2)**2/2)).simplify()
newsin = the1-the2

Test2 = (Test1.subs(smp.cos(the1 - the2), newcos)).subs(smp.sin(the1 - the2), newsin)

smallang = expand(Test2).simplify()
smallang2 = expand(smallang)
smallangtidy = smallang2.simplify()

psi1, psi2 = smp.symbols(r'\psi_1, \psi_2', cls=smp.Function)

psi1 = psi1(t)
psi2 = psi2(t)

a1, a2 = smp.symbols('a1 a2')
b1, b2 = smp.symbols('b1 b2')

lm1 = a1*psi1 + a2*psi2
lm2 = b1*psi1 + b2*psi2

linearH = ((smallang.subs(the2, lm2)).subs(the1, lm1)).simplify()

#collect((expand(linearH)), psi1*psi2)

#stuff = (expand(linearH)).simplify()

th1 = 1 - the1**2/2

#%%
#Poincare plotter
import numpy as np
import sympy as smp
from scipy.integrate import odeint
import matplotlib.pyplot as plt

#for i in range(200,1001,50):
for i in range(1):

    E=(i+0.6)

    def xy_dpend(x_y_z_w,tspan):
        x, y, z, w = x_y_z_w

        a = z
        b = w
        c = ((w**2*np.sin(y-x))+(-2*np.sin(x))+(z**2*np.sin(y-x)*np.cos(y-x))+(np.sin(y)*np.cos(y-x)))/(2 - (np.cos(y-x))**2)
        d = ((w**2*np.sin(y-x)*np.cos(y-x))+(-2*np.sin(x)*np.cos(y-x))+(2*z**2*np.sin(y-x))+(2*np.sin(y)))/((np.cos(y-x))**2 - 2)
        return[a,b,c,d]

    repeats = 75

    for reploop  in range(repeats):

        px1 = 2*(np.random.random((1))-0.49999999)*np.sqrt(E);
        py1 = -px1 + np.sqrt(2*E - px1**2);
        xp1 = 0
        yp1 = 0

        x_y_z_w0 = [xp1, yp1, px1, py1]

        tspan = np.linspace(1,1000,10000)
        x_t = odeint(xy_dpend, x_y_z_w0, tspan)
        siztmp = np.shape(x_t)
        siz = siztmp[0]

        y1 = np.mod(x_t[:,0]+np.pi,2*np.pi) - np.pi
        y2 = np.mod(x_t[:,1]+np.pi,2*np.pi) - np.pi
        y3 = np.mod(x_t[:,2]+np.pi,2*np.pi) - np.pi
        y4 = np.mod(x_t[:,3]+np.pi,2*np.pi) - np.pi

        py = np.zeros(shape=(10000*repeats,))
        yvar = np.zeros(shape=(10000*repeats,))
        cnt = -1
        last = y1[1]
        for rep in range(2,siz):
            if (last < 0)and(y1[rep] > 0):
                cnt = cnt+1
                del1 = -y1[rep-1]/(y1[rep] - y1[rep-1])
                py[cnt] = y4[rep-1] + del1*(y4[rep]-y4[rep-1])
                yvar[cnt] = y2[rep-1] + del1*(y2[rep]-y2[rep-1])
                last = y1[rep]
            else:
                last = y1[rep]

        plt.figure(i)
        plt.title(f'E = {E}')
        plt.xlabel(r"$\theta_2$", fontsize=14)
        plt.ylabel(r"$\dot{\theta}_2$", fontsize=14, rotation=0)
        lines = plt.plot(yvar,py,'o',ms=1)
        #plt.savefig(r'PoincareSite\inbetweens\E'+str(E)+'.png')

    #plt.close()
#%%
#Poincare + Lyapunov
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import sympy as smp


def xy_dpend(x_y_z_w,tspan):
    x, y, z, w = x_y_z_w

    a = z
    b = w
    c = ((w**2*np.sin(y-x))+(-2*np.sin(x))+(z**2*np.sin(y-x)*np.cos(y-x))+(np.sin(y)*np.cos(y-x)))/(2 - (np.cos(y-x))**2)
    d = ((w**2*np.sin(y-x)*np.cos(y-x))+(-2*np.sin(x)*np.cos(y-x))+(2*z**2*np.sin(y-x))+(2*np.sin(y)))/((np.cos(y-x))**2 - 2)
    return[a,b,c,d]

E = 4

#rndvar = np.random.random((1))
rndvar = 0.7

px1 = 2*(rndvar-0.49999999)*np.sqrt(E);
py1 = -px1 + np.sqrt(2*E - px1**2);
xp1 = 0
yp1 = 0

x_y_z_w0 = [xp1, yp1, px1, py1]

tspan = np.linspace(1,1000,10000)
x_t = odeint(xy_dpend, x_y_z_w0, tspan)
siztmp = np.shape(x_t)
siz = siztmp[0]

y1 = np.mod(x_t[:,0]+np.pi,2*np.pi) - np.pi
y2 = np.mod(x_t[:,1]+np.pi,2*np.pi) - np.pi
y3 = np.mod(x_t[:,2]+np.pi,2*np.pi) - np.pi
y4 = np.mod(x_t[:,3]+np.pi,2*np.pi) - np.pi

py = np.zeros(shape=(1000))
yvar = np.zeros(shape=(1000))
cnt = -1
last = y1[1]
for rep in range(2,siz):
    if (last < 0)and(y1[rep] > 0):
        cnt = cnt+1
        del1 = -y1[rep-1]/(y1[rep] - y1[rep-1])
        py[cnt] = y4[rep-1] + del1*(y4[rep]-y4[rep-1])
        yvar[cnt] = y2[rep-1] + del1*(y2[rep]-y2[rep-1])
        last = y1[rep]
    else:
        last = y1[rep]

plt.figure(2)

lines = plt.plot(yvar,py,'o',ms=1)
plt.show()

px1 = 2*(rndvar-0.49999000)*np.sqrt(E);
py1 = -px1 + np.sqrt(2*E - px1**2);
xp1 = 0
yp1 = 0

x_y_z_w0 = [xp1, yp1, px1, py1]

tspan = np.linspace(1,1000,10000)
x_t = odeint(xy_dpend, x_y_z_w0, tspan)
siztmp = np.shape(x_t)
siz = siztmp[0]

y11 = np.mod(x_t[:,0]+np.pi,2*np.pi) - np.pi
y22 = np.mod(x_t[:,1]+np.pi,2*np.pi) - np.pi
y33 = np.mod(x_t[:,2]+np.pi,2*np.pi) - np.pi
y44 = np.mod(x_t[:,3]+np.pi,2*np.pi) - np.pi

py = np.zeros(shape=(1000))
yvar = np.zeros(shape=(1000))
cnt = -1
last = y11[1]
for rep in range(2,siz):
    if (last < 0)and(y11[rep] > 0):
        cnt = cnt+1
        del1 = -y11[rep-1]/(y11[rep] - y11[rep-1])
        py[cnt] = y44[rep-1] + del1*(y44[rep]-y44[rep-1])
        yvar[cnt] = y22[rep-1] + del1*(y22[rep]-y22[rep-1])
        last = y11[rep]
    else:
        last = y11[rep]

plt.figure(2)
lines = plt.plot(yvar,py,'o',ms=1)
plt.title(f'E = {E}', fontsize=14)
plt.xlabel(r"$\theta_2$", fontsize=14)
plt.ylabel(r"$\dot{\theta}_2$", fontsize=14, rotation=0)
plt.show()

yy1 = [1]*2000
yy2 = [1]*2000
yy3 = [1]*2000
yy4 = [1]*2000
lyap = [1]*2000
for n in range(2000):
    yy1[n] = y11[n]-y1[n]
    yy2[n] = y22[n]-y2[n]
    yy3[n] = y33[n]-y3[n]
    yy4[n] = y44[n]-y4[n]
    lyap[n] = (np.log((np.sqrt(yy1[n]**2+yy2[n]**2+yy3[n]**2+yy4[n]**2))/(np.sqrt(yy1[0]**2+yy2[0]**2+yy3[0]**2+yy4[0]**2))))
#%%
#Also lyapunov
plt.figure(3)
plt.title(f'Lyapunov Exponents for Increasing Energies', fontsize=14)
plt.xlabel(r"Iterations (n)", fontsize=14)
#plt.ylabel(r"$\lambda$", fontsize=14, rotation=0)
plt.ylabel(r"$\ln{\left( \frac{\delta_n}{\delta_0} \right)}$", fontsize=14, rotation=0)
plt.plot(lyap, 'o', ms=1)
plt.show()