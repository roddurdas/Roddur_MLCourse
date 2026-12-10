// Scalar evaluation of the declared analytic model. No fast-math is used.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" double review_loglike(const double* u, const double* observed,
    const double* templates, const double* response, const double* sigma,
    const double* rayleigh, int length, int bins) {
  const double pi = 3.14159265358979323846;
  const double mass = 1.0 + 7.0*u[0];
  const double iron = 1.0 - std::sqrt(1.0-u[1]);
  const double rock = (1.0-iron)*u[2];
  const double water = 1.0-iron-rock;
  const double hhe = std::pow(10.0,-4.0+std::log10(2000.0)*u[3]);
  const double mz = mass*(1.0-hhe);
  const double rfe = .977*std::pow(mz,.297);
  const double rr = 1.007*std::pow(mz,.275);
  const double rw = 1.410*std::pow(mz,.380);
  const double core = std::pow(iron*rfe*rfe*rfe+rock*rr*rr*rr+water*rw*rw*rw,1.0/3.0);
  const double temperature = 200.0+1000.0*u[8];
  const double age = 1.0+9.0*u[9];
  const double envelope = 2.06*std::pow(mass,-.21)*std::pow(hhe/.05,.59)
      *std::pow(std::pow(temperature/278.5,4.0),.044)*std::pow(age/5.0,-.18);
  const double radius = core+envelope;
  if (radius < 1.0 || radius > 3.5) return -std::numeric_limits<double>::infinity();
  const double lower[4] = {-13.8,-18.4,-18.4,-13.8};
  const double upper[4] = {-.7,-.7,-.7,2.3};
  double abundance[4], total = 1.0;
  for (int j=0;j<4;++j) {abundance[j]=std::exp(lower[j]+(upper[j]-lower[j])*u[4+j]); total+=abundance[j];}
  for (int j=0;j<4;++j) abundance[j]/=total;
  const double background = 1.0/total;
  const double mu = background*(.85*2.01588+.15*4.002602)+abundance[0]*18.01528
      +abundance[1]*44.0095+abundance[2]*16.0425+abundance[3]*28.0134;
  const double radius_m = radius*6.371e6;
  const double gravity_cgs = 6.67430e-8*mass*5.9722e27/std::pow(radius*6.371e8,2.0);
  const double gravity = gravity_cgs/100.0;
  const double scale = 1.380649e-23*temperature/(mu*1.66053906660e-27*gravity);
  const double cloud = std::clamp(std::log(10.0/std::pow(10.0,-6.0+8.0*u[12])),0.0,20.0);
  const double slant = std::sqrt(2.0*pi*radius_m/scale);
  std::vector<double> depth(length);
  for (int j=0;j<length;++j) {
    const double opacity = 1e-6 + 10.0*abundance[0]*18.01528/mu*templates[j]
        +20.0*abundance[1]*44.0095/mu*templates[length+j]
        +12.0*abundance[2]*16.0425/mu*templates[2*length+j]
        +2e-5*.85*background*rayleigh[j];
    const double tau = std::max(opacity*(1e6/gravity)*slant,1e-12);
    const double e1 = tau>700.0 ? 0.0 : -std::expint(-tau);
    const double gas = std::clamp(.5772156649015329+std::log(tau)+e1,0.0,20.0);
    const double transit = radius_m+scale*std::max(gas,cloud);
    depth[j] = 1e6*std::pow(transit/(.45*6.957e8),2.0);
  }
  const double sm=.05*mass, sr=.02*radius;
  double result = -.5*(std::pow((observed[0]-mass)/sm,2.0)
      +std::pow((observed[1]-radius)/sr,2.0)+2.0*std::log(sm)+2.0*std::log(sr)+2.0*std::log(2*pi));
  for (int i=0;i<bins;++i) {
    double value = 0.0;
    for (int j=0;j<length;++j) {
      const double weight = response[i*length+j];
      if (weight != 0.0) value += weight*depth[j];
    }
    result -= .5*(std::pow((observed[2+i]-value)/sigma[i],2.0)
                    +2.0*std::log(sigma[i])+std::log(2*pi));
  }
  return result;
}
