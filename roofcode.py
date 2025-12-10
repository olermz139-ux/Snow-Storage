import sys
sys.path.insert(0, 'Libraries/')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
from IPython.display import clear_output
from datetime import datetime
from scipy.interpolate import interp1d
interp_method = 'cubic'
import scipy.constants as csts
from scipy.integrate import solve_ivp
from Libraries import thermodynamics as thermo
from Libraries import HT_external_convection as extconv
from Libraries import HT_natural_convection as natconv
from Libraries import HT_thermal_resistance as res
onehour = 3600. # s
oneday = 24*onehour # s
rho_concrete = 2400. #kg/m^3
C_p_concrete = 1000. #J/kg
k_concrete = 0.17 # W/(m.K)
absorptivity_concrete = 0.5
H_concrete = 0.05 # m
alpha_concrete = k_concrete/(rho_concrete*C_p_concrete) #m^2/s
dz = 0.002 # mesh size (m)
T_s_inside = 12. #C
Lslab = 10.
yearstart = 2017
yearend = 2017
def read_excel(file, engine=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # return pd.read_excel(file,header=0,converters= {'datetime': pd.to_datetime}, engine=engine)
        return pd.read_excel(file,header=0, engine=engine)

climatevars = ['temp', 'dew', 'humidity', 'precip', 'windspeed', 'cloudcover', 'solarradiation']

def outsideconvection(Uinf, T_f,Tinf, air_f,Lplate, Ts):
    hconv_f = 0.0
    hconv_n = 0.0
    Re = np.abs(Uinf)*Lplate/air_f.nu
    Gr = natconv.Gr(beta=air_f.beta,DT=np.abs(Ts-Tinf),D=Lplate,nu=air_f.nu)
    Ra = natconv.Ra(beta=air_f.beta,DT=np.abs(Ts-Tinf),D=Lplate,nu=air_f.nu,alpha=air_f.alpha)
    if (Uinf < 0.15):
        ForcedConvection = False
        NaturalConvection = True
    else:
        Ri = Gr / Re**2
        if Ri < 0.1:
            ForcedConvection = True
            NaturalConvection = False
        elif Ri > 10:
            ForcedConvection = False
            NaturalConvection = True
        else:
            ForcedConvection = True
            NaturalConvection = True
    if ForcedConvection:
        if (Re <= 5e5):
            airflow = extconv.FlatPlate('laminar','isothermal',U_infty=Uinf,nu=air_f.nu,alpha=air_f.alpha, L=Lplate,xi=0,Re_xc= 5e5)
            airflow.average(Lplate)
            hconv_f = airflow.Nu_ave*air_f.k/Lplate
        elif Re > 5e5:
            airflow = extconv.FlatPlate('mixed','isothermal',U_infty=Uinf,nu=air_f.nu,alpha=air_f.alpha, L=Lplate,xi=0,Re_xc= 5e5)
            airflow.average(Lplate)
            hconv_f = airflow.Nu_ave*air_f.k/Lplate
    else:
        hconv_f = 0
    #Natural convection flux
    if NaturalConvection and Ra > 1e4:
        if Ts >= Tinf:
            airflow = natconv.FlatPlate(Ra,air_f.Pr,'upper','hot')
        else:
            airflow = natconv.FlatPlate(Ra,air_f.Pr,'upper','cold')
        hconv_n = airflow.Nu*air_f.k/Lplate
    else:
        hconv_n = 0
    #Total convection flux (here not a function of Ri)
    h = hconv_n + hconv_f
    qpp = h*(Tinf - Ts)

    return qpp

def T_sky(Tdp,cc,Tinf,Ts):
    eps_sky = 1
    eps_clear = 0.711 + 0.56*(Tdp/100.) + 0.73*(Tdp/100.)**2
    Ca = 1. + 0.02224*cc + 0.0035*cc**2 + 0.00028*cc**3
    Tsky  = (Ca*eps_clear)**0.25*thermo.C2K(Tinf)
    hr = eps_sky*csts.sigma*(Tsky+thermo.C2K(Ts))* \
        (Tsky**2+thermo.C2K(Ts)**2)
    return Tsky,hr
def skyradiation(Tdp,cc,Tinf,Ts):
    # Ts must be in Celsius
    Tsky,hr = T_sky(Tdp,cc,Tinf,Ts)
    qsky = hr*(Tsky - thermo.C2K(Ts))
    return qsky

def T_wet_bulb(T,RH):
    return T * np.arctan(0.1515977*(RH + 8.313659)**0.5) + np.arctan(T + RH) \
            - np.arctan(RH - 1.676331) + 0.00391838*RH**1.5*np.arctan(0.023101*RH) \
            - 4.686035
def rain(pr,Tinf,RH,Ts):
    Twb = T_wet_bulb(Tinf,RH)
#     print("rain",pr,Twb,Tinf,RH,Ts)
    rho = 1000.
    Cp = 4.19e3
    return rho*Cp*pr*(Twb - Ts)

def f(t,T):
    global rho_concrete,dz,k_concrete,C_p_concrete,absorptivity_concrete,Lslab
    global T_atmospheric,U_atmospheric,dew_point,cloud_cover,rain_rate,relative_humidity,sun_irradiation,skyradiation
    rhs = np.zeros((N),dtype='float')
    Tinf = T_atmospheric(t)
    Uinf = U_atmospheric(t)
    Tdp = dew_point(t)
    cc = cloud_cover(t)
    pr = rain_rate(t)
    rh = relative_humidity(t)
    Ts = T[-1] + 0.5*(T[-1] - T[-2])
    T_f = (Ts + Tinf)/2
    air_f = thermo.Fluid('air',T_f,"C")

    qpp_outside = sun_irradiation(t)*absorptivity_concrete
    qpp_outside += skyradiation(Tdp,cc,Tinf,Ts)
    qpp_outside += outsideconvection(Uinf, T_f,Tinf, air_f,Lslab, Ts)
    qpp_outside += rain(pr,Tinf,rh,Ts)
    T_m1 = 2*T_s_inside - T[0]
    rhs[1:-1] = k_concrete*(T[2:] - T[1:-1])/dz \
              - k_concrete*(T[1:-1] - T[:-2])/dz
    rhs[0] = k_concrete*(T[1] - T[0])/dz \
              - k_concrete*(T[0] - T_m1)/dz
    rhs[-1] = qpp_outside  \
             - k_concrete*(T[-1] - T[-2])/dz
    rhs /= dz*(rho_concrete*C_p_concrete)
    return rhs

dt = 10.
t_max = 184*oneday
Delta_t_sample = 0.25*onehour
tsim = 0.
Nsamples = int(t_max/Delta_t_sample) + 1
N = int(H_concrete/dz)
Tall = np.zeros((N,Nsamples),dtype='float')
time_samples = np.zeros((Nsamples),dtype='float')

print("The finite volume method uses %i cells" %(N))
Tini = np.zeros((N),dtype='float') #initial temperature field
z = np.zeros((N),dtype='float')
# create grid points
for j in range(N):
    z[j] = (j+1/2)*dz

dt = 7.5*60
df = []
for nyear, year in enumerate(range(yearstart,yearend+1,1)):
    print(year)
    fname = "ClimateData/BurlingtonVT%s-01-01to%s-12-31.xlsx" %(str(year),str(year))
    print(fname)
    weather = read_excel(fname)
    weather['datetime'] = pd.to_datetime(weather['datetime'])
    weather = weather[weather['datetime'] >= pd.to_datetime('%s-04-01 0:00:00' %str(year))]
    weather = weather[weather['datetime'] <= pd.to_datetime('%s-11-01 00:00:00' %str(year))]
    t_data = np.arange(0,(weather.shape[0])*3600,3600)
    t_max = (weather.shape[0]-1)*3600
    Nsamples = int(t_max/Delta_t_sample) + 1
    print(weather.shape[0]/24,weather['datetime'].iloc[0],weather['datetime'].iloc[-1])
    Duration_sim = ((weather.shape[0])-1)*3600
    sinceepoch = pd.Timedelta(weather['datetime'].iloc[0] - datetime(1970, 1, 1)).total_seconds()
    U_atm = np.abs(weather['windspeed'][:].to_numpy()/3.6) #converted from km/h to m/s
    T_atm = weather['temp'][:].to_numpy()
    q_sun = weather['solarradiation'][:].to_numpy()
    # CC = weather['Cloud Cover'][:].to_numpy()
    cc = weather['cloudcover'][:].to_numpy()/100. # converted from % to fraction
    rh = weather['humidity'][:].to_numpy() # left as %
    p_r = weather['precip'][:].to_numpy()*1e-3/(15*60) #converted to mm to m/s
    T_dp = weather['dew'][:].to_numpy()
    f_U_atm = interp1d(t_data,U_atm,kind=interp_method)
    def U_atmospheric(t):
        global f_U_atm
        return np.maximum(f_U_atm(t),0.)
    f_T_atm = interp1d(t_data,T_atm,kind=interp_method)
    def T_atmospheric(t):
        global f_T_atm
        return f_T_atm(t)
    f_q_sun = interp1d(t_data,q_sun,kind=interp_method)
    def sun_irradiation(t):
        global f_q_sun
        return np.maximum(f_q_sun(t),0.)
    f_CC = interp1d(t_data,cc,kind=interp_method)
    def cloud_cover(t):
        global f_CC
        return np.clip(f_CC(t),0.,1.)
    f_T_dp = interp1d(t_data,T_dp,kind=interp_method)
    def dew_point(t):
        global f_T_dp
        return f_T_dp(t)
    f_RH = interp1d(t_data,rh,kind=interp_method)
    def relative_humidity(t):
        global f_RH
        return np.clip(f_RH(t),0.,100.)
    f_rain = interp1d(t_data,p_r,kind=interp_method)
    def rain_rate(t):
        global f_rain
        return np.maximum(f_rain(t),0.)
    tsim = 0
    isample = 0
    time_samples = np.zeros((Nsamples),dtype='float')
    Tall = np.zeros((N,Nsamples),dtype='float')
    Tini = T_s_inside + (T_atmospheric(0.) - T_s_inside)*z/H_concrete
    Tall[:,isample] = np.copy(Tini)
    while tsim < t_max:
        T_ini = np.copy(Tall[:,isample])
        tsim_old = tsim
        tsim += Delta_t_sample
        sol = solve_ivp(f,[tsim_old,tsim], T_ini,method='RK23',t_eval=[tsim_old,tsim],max_step=dt)
        isample += 1
        Tall[:,isample] = np.copy(sol.y[:,1])
        q = k_concrete*np.gradient(Tall,z,axis=0)*Lslab**2
        time_samples[isample] = tsim
        print(tsim/t_max,tsim/onehour,isample)
        clear_output(wait=True)
    d = {'heat rate inner surface (W)': q[0], 'heat rater outer surface (W)': q[-1]}
    df.append(pd.DataFrame(data = d, index= pd.to_datetime((time_samples +sinceepoch).astype(int), unit='s')))

with pd.ExcelWriter('roof_heat_rate.xlsx',mode='a') as writer:
    for nyear, year in enumerate(range(yearstart,yearend+1,1)):
        df[nyear].to_excel(writer, sheet_name=str(year))
