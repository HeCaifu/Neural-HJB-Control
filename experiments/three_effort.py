"""Post-hoc effort sensitivity. Fixed route selector and fresh replay of batch three."""
from three_models import *
import three_beam as beam


class Price(beam.Risk):
    @torch.no_grad()
    def action(self,r,k,x):
        price=torch.full((len(x),),.001,device='cuda')
        return self.steps[r].policy(k,beam.vec(x[:,:self.d]),self.net[r][k+1],price)[:,1].cpu().numpy()


def run(a):
    torch.set_float32_matmul_precision('highest')
    beam.routes=[route(8,i) for i in range(3)]
    plant=ModalBeam(64)
    plant.N=21
    with np.load(a.gpu/'start.npz') as dat:
        x=dat['x']
        keep=dat['keep']
        route_id=dat['M'].argmin(1)
    w=plant.noise(a.paths,a.test)[32:,keep]
    assert hashlib.sha256(w.tobytes()).hexdigest()==json.loads((a.gpu/'input.json').read_text())['hash']
    rows=[]
    pairs=[]
    raw={}
    for k in ['MM','MN']:
        with np.load(a.gpu/f'{k}.npz') as f:
            assert np.array_equal(f['route'],route_id)
            raw[k]=(f['hit'],f['effort'])
    for k,c in [('price',Price(a,8)),('mpc3000',beam.Cov(8,3000))]:
        row=beam.simulate(a,plant,w,x,{8:c},k,'8' if k=='price' else 'mpc',route_id)
        rows.append(row)
        save(a.out/'results.csv',rows)
        with np.load(a.out/f'{k}.npz') as f:raw[k]=(f['hit'],f['effort'])
    for l,r in [('price','MM'),('price','MN'),('price','mpc3000'),('MN','mpc3000'),('mpc3000','MM')]:
        for j,field in enumerate(['pp','effort']):
            delta=(raw[l][j]-raw[r][j])*(100 if j==0 else 1)
            half=1.96*delta.std(ddof=1)/np.sqrt(len(x))
            pairs.append(dict(left=l,right=r,field=field,delta=delta.mean(),
                       lo=delta.mean()-half,hi=delta.mean()+half,ratio=raw[l][j].mean()/raw[r][j].mean()))
    save(a.out/'paired.csv',pairs)
