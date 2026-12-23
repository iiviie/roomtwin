"""Clean generated meshes, place them, project k-means region colours from one photo; write npz for Blender. Local only."""
import sys,json,numpy as np,trimesh,cv2
sys.path.insert(0,'methods/objfit_probe'); sys.argv=['x']; import fit
from scipy.spatial import cKDTree
W='work/research-objects/'; out={}
for name,g,j,v,k in (('chair','chair_7280.glb','chair_gen_fit.json','7280',2),('bean','beanbag_7282.glb','bean_fit.json','7282',7)):
    m=trimesh.load(W+'gen/'+g,force='mesh'); parts=trimesh.graph.connected_components(m.face_adjacency,min_len=1); big=max(map(len,parts)); m.update_faces(np.isin(np.arange(len(m.faces)),np.concatenate([p for p in parts if len(p)>.02*big]))); m.remove_unreferenced_vertices(); trimesh.smoothing.filter_taubin(m,iterations=12)
    r=json.load(open(W+'gen/'+j)); V=np.asarray(m.vertices); lo,hi=V.min(0),V.max(0); Q=(V-[(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2])/max(hi[0]-lo[0],hi[2]-lo[2])*r['scale']; c,s=np.cos(r['yaw']),np.sin(r['yaw']); X=np.c_[r['x']+c*Q[:,0]+s*Q[:,2],Q[:,1],r['z']-s*Q[:,0]+c*Q[:,2]]; F=np.asarray(m.faces)
    im=cv2.bilateralFilter(cv2.imread(W+f'vlm/img/IMG_{v}.jpg'),9,40,9); K,R,t=fit.cam(v); uv=fit.proj(v,X); z=(X@R.T+t)[:,2]; Z=np.full(im.shape[:2],0,np.float32); zf=z[F].mean(1)
    for i in np.argsort(-zf): cv2.fillConvexPoly(Z,uv[F[i]].round().astype(np.int32),float(zf[i]))
    p=np.clip(uv.round().astype(int),0,np.array(im.shape[1::-1])-1); mask=cv2.imread(W+f"gen/in/{'chair_7280_mask' if name=='chair' else 'beanbag_7282_hand'}.png",0)[p[:,1],p[:,0]]>0; vis=(np.abs(Z[p[:,1],p[:,0]]-z)<.02)&mask
    col=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[p[:,1],p[:,0]].astype(np.float32); _,lab,cen=cv2.kmeans(col[vis],k,None,(3,40,.5),4,cv2.KMEANS_PP_CENTERS); L=np.zeros(len(X),int); L[vis]=lab.ravel(); T=cKDTree(X[vis]); L[~vis]=lab.ravel()[T.query(X[~vis])[1]]
    nb=cKDTree(X).query(X,k=25)[1]; 
    for _ in range(4): L=np.stack([(L[nb]==q).sum(1) for q in range(k)],1).argmax(1)
    rgb=cv2.cvtColor(np.clip(cen,0,255).astype(np.uint8)[None],cv2.COLOR_LAB2RGB)[0]/255.; lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4); print(name,'visible',round(vis.mean(),2),'colours',np.round(lin,3).tolist()); out[name+'_V']=np.c_[X[:,0],-X[:,2],X[:,1]]; out[name+'_F']=F; out[name+'_L']=L[F].max(1); out[name+'_C']=lin
np.savez_compressed(W+'gen/hybrid.npz',**out)
