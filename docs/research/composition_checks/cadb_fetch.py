"""Get only the CADB annotation files (3.5 MB) out of the authors' 2.1 GB zip, using HTTP range requests.

  python cadb_fetch.py <Dropbox link from github.com/bcmi/Image-Composition-Assessment-Dataset-CADB, ending in dl=1> outdir
"""
import io, os, sys, urllib.request, zipfile


class HttpFile(io.RawIOBase):
    def __init__(s, url, block=1<<21):
        s.url=url; s.block=block; s.pos=0; s.cache={}; s.bytes=0
        r=urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-0'}),timeout=60)
        s.size=int(r.headers['Content-Range'].split('/')[1])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0): s.pos={0:0,1:s.pos,2:s.size}[w]+o; return s.pos
    def _blk(s,i):
        if i not in s.cache:
            a=i*s.block; b=min(s.size,a+s.block)-1
            s.cache[i]=urllib.request.urlopen(urllib.request.Request(s.url,headers={'Range':f'bytes={a}-{b}'}),timeout=120).read(); s.bytes+=b-a+1
            if len(s.cache)>64: s.cache.pop(next(iter(s.cache)))
        return s.cache[i]
    def read(s,n=-1):
        if n<0: n=s.size-s.pos
        out=b''
        while n>0 and s.pos<s.size:
            i=s.pos//s.block; o=s.pos-i*s.block; c=s._blk(i)[o:o+n]; out+=c; s.pos+=len(c); n-=len(c)
        return out
    def readinto(s,b):
        d=s.read(len(b)); b[:len(d)]=d; return len(d)


if __name__ == "__main__":
    f = HttpFile(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True); z = zipfile.ZipFile(f)
    for m in z.infolist():
        if m.filename.endswith(".json") and "__MACOSX" not in m.filename: open(os.path.join(sys.argv[2], os.path.basename(m.filename)), "wb").write(z.read(m))
    print(f"fetched {f.bytes / 1e6:.1f} MB of {f.size / 1e6:.0f} MB")
