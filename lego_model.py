import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng=np.random.default_rng(20261222); N=500000
out=Path(__file__).parent; fig=out/"figures"; fig.mkdir(exist_ok=True)

def q(x): return {str(k):float(np.quantile(x,k/100)) for k in [5,10,25,50,75,90,95]}
def lognorm(median,sigma,n=N): return np.exp(rng.normal(math.log(median),sigma,n))

# scenarios: contact area mm2 median, protrusion mm, stability probability in random floor scatter, shear factor
scenarios={
 "2x4 flat, studs up": dict(area=72, protrusion=11.3, scatter=0.30, shear=1.0),
 "2x4 flat, underside rim up": dict(area=150, protrusion=9.6, scatter=0.30, shear=0.9),
 "2x4 long side edge up": dict(area=42, protrusion=15.8, scatter=0.12, shear=1.15),
 "2x4 short side edge up": dict(area=22, protrusion=15.8, scatter=0.06, shear=1.2),
 "2x4 corner up, trapped": dict(area=7, protrusion=18, scatter=0.01, shear=1.35),
 "1x1 brick, stud up": dict(area=18, protrusion=11.3, scatter=0.08, shear=1.05),
 "1x1 corner up, trapped": dict(area=4, protrusion=13, scatter=0.005, shear=1.4),
 "2x2 plate edge up": dict(area=18, protrusion=15.8, scatter=0.04, shear=1.3),
 "Slope brick ridge up": dict(area=28, protrusion=12, scatter=0.08, shear=1.1),
 "1x1 cone tip up": dict(force_cap=250, area=2.0, protrusion=11.3, scatter=0.002, shear=1.5),
 "Tooth or claw tip up": dict(force_cap=90, area=1.5, protrusion=9, scatter=0.002, shear=1.55),
 "Antenna or plant stem tip up": dict(force_cap=25, area=1.0, protrusion=14, scatter=0.001, shear=1.6),
 "Spear tip up": dict(force_cap=35, area=0.8, protrusion=16, scatter=0.001, shear=1.65),
 "Technic axle end up": dict(force_cap=300, area=6, protrusion=16, scatter=0.003, shear=1.3),
 "Gear tooth up": dict(force_cap=180, area=3, protrusion=12, scatter=0.004, shear=1.45),
 "Cheese slope ridge up": dict(force_cap=400, area=10, protrusion=9.6, scatter=0.03, shear=1.35),
 "1x1 tile corner up": dict(force_cap=500, area=4, protrusion=3.2, scatter=0.02, shear=1.3),
 "Baseplate corner up": dict(force_cap=500, area=5, protrusion=3.2, scatter=0.005, shear=1.25),
 "1x1 round plate stud up": dict(force_cap=400, area=18, protrusion=5, scatter=0.05, shear=1.0),
}
regions={
 "Heel": dict(load=0.85,ppt=1000,sensitivity=0.75),
 "Ball of foot": dict(load=0.95,ppt=700,sensitivity=1.0),
 "Arch": dict(load=0.65,ppt=500,sensitivity=1.35),
 "Toes": dict(load=0.45,ppt=650,sensitivity=1.1),
}
floors={"Hardwood/tile":1.0,"Low carpet":0.65,"Thick carpet":0.4,"Sock on hardwood":0.85,"Thin shoe":0.25}

mass=np.clip(rng.normal(75,15,N),40,140)
# Reference adult foot: about 271 mm long. Smaller contact patch raises load share slightly.
foot_length_mm=271
foot_factor=(280/foot_length_mm)**0.5
gait=np.clip(lognorm(1.15,0.22),0.5,1.8)  # vertical GRF multiple during step
results={}
for sname,sp in scenarios.items():
    area=lognorm(sp["area"],0.35)
    for rname,rp in regions.items():
        # arch load lower total but sensitivity high; brick load share rises with protrusion
        load_share=np.clip((0.35+0.035*sp["protrusion"])*foot_factor+rng.normal(0,0.08,N),0.15,0.95)
        force=mass*9.81*gait*rp["load"]*load_share
        if "force_cap" in sp: force=np.minimum(force, lognorm(sp["force_cap"],0.3))
        pressure_kpa=force/(area*1e-6)/1000
        pain=np.log10(pressure_kpa/rp["ppt"])*rp["sensitivity"]*sp["shear"]
        # pain index scaled 0-10 illustrative, saturating
        pain10=np.clip(4+1.3*pain,0,10)
        results[f"{sname} | {rname}"]={
          "scenario":sname,"region":rname,"scatter_probability":sp["scatter"],
          "pressure_mpa":q(pressure_kpa/1000),"pain_index":q(pain10),
          "force_n_median":float(np.median(force)),"pain_score":q(4+1.3*pain),"area_mm2_median":float(np.median(area)),
          "expected_pain_contribution":float(np.median(pain10)*sp["scatter"]/4),
        }
ranked=sorted(results.values(),key=lambda x:x["pain_score"]["50"],reverse=True)
expected=sorted(results.values(),key=lambda x:x["expected_pain_contribution"],reverse=True)

# angle sweep for 2x4: yaw 0 long edge aligned with foot, 90 short; tilt lifts one corner
yaw=np.linspace(0,90,181); tilt=np.linspace(0,45,91)
Y,T=np.meshgrid(yaw,tilt)
# effective contact length falls with yaw and tilt; width narrows as corner takes load
length=31.8*np.cos(np.radians(Y))+15.8*np.sin(np.radians(Y))
corner_factor=np.exp(-T/14)
area_grid=np.maximum(4, length*(0.35+1.25*corner_factor)*np.exp(-T/55))
force_ref=75*9.81*1.15*0.65*0.85
pressure_grid_raw=force_ref/(area_grid*1e-6)/1e6
# Normalise sweep to Monte Carlo trapped 2x4 corner arch median so partly tipped cannot beat fully trapped
trapped=[r for r in ranked if r['scenario']=='2x4 corner up, trapped' and r['region']=='Arch'][0]
pressure_grid=pressure_grid_raw*(trapped['pressure_mpa']['50']/pressure_grid_raw.max())
pain_grid=np.clip(4+1.3*np.log10(pressure_grid*1000/500)*1.35*1.25,0,10)
idx=np.unravel_index(np.argmax(pain_grid),pain_grid.shape)
optimum={"yaw_deg":float(Y[idx]),"tilt_deg":float(T[idx]),"area_mm2":float(area_grid[idx]),
"pressure_mpa":float(pressure_grid[idx]),"pain_index":float(pain_grid[idx])}
# practical optimum excluding fully trapped vertical corner: tilt <=30
mask=T<=30; idx2=np.unravel_index(np.argmax(np.where(mask,pain_grid,-1)),pain_grid.shape)
practical={"yaw_deg":float(Y[idx2]),"tilt_deg":float(T[idx2]),"area_mm2":float(area_grid[idx2]),
"pressure_mpa":float(pressure_grid[idx2]),"pain_index":float(pain_grid[idx2])}

payload={"scenarios":scenarios,"regions":regions,"floors":floors,"ranked_top15":ranked[:15],
"expected_top15":expected[:15],"angle_optimum":optimum,"practical_optimum":practical,"draws":N,"seed":20261222,"foot_length_mm":foot_length_mm}
(out/"results.json").write_text(json.dumps(payload,indent=2))
top=ranked[0]
macros=[rf"\newcommand{{\TopScenario}}{{{top['scenario']}}}",
rf"\newcommand{{\TopRegion}}{{{top['region'].lower()}}}",
rf"\newcommand{{\TopPressure}}{{{top['pressure_mpa']['50']:.1f}}}",
rf"\newcommand{{\TopPain}}{{{top['pain_score']['50']:.1f}}}",
rf"\newcommand{{\OptYaw}}{{{practical['yaw_deg']:.0f}}}",
rf"\newcommand{{\OptTilt}}{{{practical['tilt_deg']:.0f}}}",
rf"\newcommand{{\OptPressure}}{{{practical['pressure_mpa']:.1f}}}"]
(out/"macros.tex").write_text("\n".join(macros)+"\n")

plt.rcParams.update({"font.family":"DejaVu Sans","axes.titlesize":11,"axes.labelsize":10})
# heatmap
fig1,ax=plt.subplots(figsize=(7.4,4.6))
im=ax.pcolormesh(Y,T,pain_grid,shading="auto",cmap="inferno")
ax.plot(practical["yaw_deg"],practical["tilt_deg"],"o",color="white",ms=8,mfc="none",mew=2)
ax.set_xlabel("Brick yaw relative to foot long axis (degrees)")
ax.set_ylabel("Tilt lifting one corner (degrees)")
ax.set_title("Pain index by angle, 2x4 brick into the arch")
fig1.colorbar(im,ax=ax,label="Illustrative pain index")
fig1.tight_layout(); fig1.savefig(fig/"fig_angle_heatmap.pdf"); fig1.savefig(fig/"fig_angle_heatmap.png",dpi=220); plt.close(fig1)
# ranking arch only
arch=[r for r in ranked if r["region"]=="Arch"]
fig2,ax=plt.subplots(figsize=(7.4,4.8))
labels=[r["scenario"] for r in arch][::-1]; vals=[r["pain_index"]["50"] for r in arch][::-1]
ax.barh(labels,vals,color="#B8860B"); ax.set_xlabel("Median illustrative pain index, arch contact")
ax.set_title("Conditional pain ranking: smaller contact wins")
ax.grid(True,axis="x",alpha=.25); fig2.tight_layout(); fig2.savefig(fig/"fig_ranking.pdf"); fig2.savefig(fig/"fig_ranking.png",dpi=220); plt.close(fig2)
# pressure ranking
fig3,ax=plt.subplots(figsize=(7.4,4.8))
vals=[r["pressure_mpa"]["50"] for r in arch][::-1]
lo=[r["pressure_mpa"]["10"] for r in arch][::-1]; hi=[r["pressure_mpa"]["90"] for r in arch][::-1]
ax.barh(labels,vals,color="#17616B")
ax.errorbar(vals,range(len(vals)),xerr=[np.array(vals)-np.array(lo),np.array(hi)-np.array(vals)],fmt="none",capsize=3,color="#333333")
ax.set_xscale("log"); ax.set_xlabel("Median contact pressure (MPa, log scale)")
ax.set_title("Contact pressure spans orders of magnitude")
ax.grid(True,which="both",axis="x",alpha=.25); fig3.tight_layout(); fig3.savefig(fig/"fig_pressure.pdf"); fig3.savefig(fig/"fig_pressure.png",dpi=220); plt.close(fig3)
# region effect for corner
corner=[r for r in ranked if r["scenario"]=="2x4 corner up, trapped"]
fig4,ax=plt.subplots(figsize=(7.2,4.2))
order=["Heel","Ball of foot","Arch","Toes"]
vals=[next(r for r in corner if r["region"]==o)["pain_index"]["50"] for o in order]
ax.bar(order,vals,color=["#999999","#17616B","#8B3A3A","#B8860B"])
ax.set_ylabel("Median illustrative pain index"); ax.set_title("Same trapped corner, different foot region")
ax.grid(True,axis="y",alpha=.25); fig4.tight_layout(); fig4.savefig(fig/"fig_region.pdf"); fig4.savefig(fig/"fig_region.png",dpi=220); plt.close(fig4)
# expected contribution
fig5,ax=plt.subplots(figsize=(7.4,4.8))
exp_arch=sorted([r for r in results.values() if r["region"]=="Arch"],key=lambda x:x["expected_pain_contribution"])
ax.barh([r["scenario"] for r in exp_arch],[r["expected_pain_contribution"] for r in exp_arch],color="#4A5D8F")
ax.set_xlabel("Scatter probability weighted pain contribution")
ax.set_title("Expected pain: common orientations dominate rare traps")
ax.grid(True,axis="x",alpha=.25); fig5.tight_layout(); fig5.savefig(fig/"fig_expected.pdf"); fig5.savefig(fig/"fig_expected.png",dpi=220); plt.close(fig5)
# floor mitigation
fig6,ax=plt.subplots(figsize=(7.2,4.2))
base=top["pain_index"]["50"]
vals=[]
for f,mult in floors.items():
    p=top["pressure_mpa"]["50"]*mult
    vals.append(min(10,4+1.3*math.log10(p*1000/500)*1.35*1.4))
ax.bar(list(floors),vals,color="#17616B"); ax.set_ylabel("Illustrative pain index")
ax.set_title("Flooring and footwear mitigation, worst case geometry")
plt.setp(ax.get_xticklabels(),rotation=18,ha="right")
ax.grid(True,axis="y",alpha=.25); fig6.tight_layout(); fig6.savefig(fig/"fig_floor.pdf"); fig6.savefig(fig/"fig_floor.png",dpi=220); plt.close(fig6)
print(json.dumps({"top":ranked[:5],"expected":expected[:5],"optimum":optimum,"practical":practical},indent=2))
