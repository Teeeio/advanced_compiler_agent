"""Screen by case. Freeze the combined selection, then run independent sweeps."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import ctypes as C
import json, sys
import torch, torch_npu, tilelang
from common import digest, differences, edge_input
from timer import DevTimer
from manifest import cases

root=Path.cwd()
sys.path[:0]=[str(root),str((root/"base/src").resolve()),str((root/"base").resolve())]
from workloads.device import set_run_device
from benchmarks.ascend.timing import _profile,_parse_ffts_profile,FLUSH_NAME,FLUSH_BYTES,WARMUP,REPEATS
from benchmarks.ascend.profile_parser import _resolve_kernel_names
from benchmarks.ascend.runner import runtime_versions

set_run_device("npu")
torch.npu.set_device(0)
sync=torch.npu.synchronize
assert (WARMUP,REPEATS,FLUSH_BYTES)==(3,15,1<<30)
env=dict(device=torch.npu.get_device_name(0),backend="opentile_ascend",aot=True,
         cann=runtime_versions(torch_npu.utils.get_cann_version),torch=torch.__version__,
         torch_npu=torch_npu.__version__,triton="offline",tilelang=tilelang.__version__,
         python=sys.version,peak=1600000000000,flush=FLUSH_BYTES,warmup=WARMUP,repeats=REPEATS,acceptance=False)
print("DEVICE",env)
Path("env.json").write_text(json.dumps(env,indent=2))
items=json.loads(Path("cases.json").read_bytes())
recorded=[json.loads(row) for row in Path("r9.jsonl").read_bytes().splitlines()]
timer=DevTimer(root/"profiles",REPEATS)
lib=C.CDLL(str(root/"aot/mini12.so"))
lib.reg12.argtypes=[C.c_int,C.c_char_p,C.c_size_t,C.c_char_p]
lib.call12.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]+[C.c_int]*6
blobs={}
plan=json.loads(Path("plan.json").read_bytes())

request=json.loads(Path("request.json").read_bytes())
case_ids=[item["case_id"] for item in items]
screen=[case_ids.index(cid) for cid in request["selected"]]
groups={"short":[("screen",screen)],"f01":[("forward",[0,1])],"f23":[("forward",[2,3])],
        "turn":[("forward",[4]),("reverse",[4])],"r32":[("reverse",[3,2])],"r10":[("reverse",[1,0])]}
assert (root.name=="short") == (request["stage"]=="screen")
assert screen==([0,1] if root.name=="short" else [0,1,2,3,4])
assert json.loads(Path("samples.jsonl").read_bytes().splitlines()[-1])["temp"]<=80

def launch(tag,out):
    slot,blocks=kernels[tag]
    stream=torch.npu.current_stream().npu_stream
    assert lib.call12(slot,stream,x.data_ptr(),out.data_ptr(),0,0,blocks,1,1,blocks)==0
    sync()

def boundary_sample(src):
    sample=torch.full_like(src,-256.)
    p=sample.unsqueeze(0) if sample.ndim==2 else sample
    planes,n,width=p.shape
    # Pure signed zeros and mixed ties with the minority sign at either endpoint.
    p[:,[0,2,3],:]=-0.
    p[:,[1,4,5],:]=0.
    p[0,2,0]=p[-1,3,-1]=0.
    p[0,4,0]=p[-1,5,-1]=-0.
    p[:,6,:]=-float("inf")
    p[-1,7,-1]=p[0,8,0]=p[-1,9,-1]=float("inf")
    p[-1,8,-1]=p[0,9,0]=float("nan")
    p[:,10,:]=float("nan")
    p[-1,11,-1]=-0.
    # Every remaining row is negative, with a unique peak at a segment boundary.
    rows=torch.arange(12,n)
    q=width//4
    cols=torch.tensor([0,q-1,q,2*q-1,2*q,3*q-1,3*q,width-1])
    # All BF16 peak integers are exactly representable and above the -256 sentinel.
    peaks=rows if n<=128 else 1+rows%240
    p[rows%planes,rows,cols[(rows//planes)%8]]=-peaks.to(src.dtype)
    return sample

def verify(expected,boundary=False):
    assert out.stride()==(stride,) and out.storage_offset()==offset
    data=storage.cpu()
    actual=data[offset:offset+n*stride:stride]
    bad=differences(actual,expected)
    if boundary:
        bits=[[f"{v&65535:04x}" for v in t.contiguous().view(torch.int16).tolist()] for t in (expected,actual)]
        print("BOUNDARY",run,cid,tag,bad,bits[0][:12],bits[1][:12])
    assert not bad,(cid,tag,bad)
    assert (data[:offset]==-777.).all() and (data[offset+n*stride:]==-777.).all()
    if stride>1:
        assert (data[offset:offset+n*stride].view(n,stride)[:,1:]==-777.).all()
    if boundary:
        return dict(expected=bits[0],actual=bits[1])

for run,indices in groups[root.name]:
    manifest=cases()
    for i in indices:
        item=items[i]
        cid=item["case_id"]
        case=manifest[cid]
        assert cid in request["selected"] and item["params"]==json.loads(json.dumps(case.params))==recorded[i]["params"]
        dim=item["params"]["dim"]
        dims=tuple(dim) if isinstance(dim,list) else dim
        torch.manual_seed(item["seed"])
        x,=case.inputs
        sync()
        assert x.is_contiguous() and x.device.type=="npu"
        n=x.shape[-2]
        size=x.nbytes+n*x.element_size()
        assert cid==recorded[i]["case_id"] and size==recorded[i]["declared_bytes"]
        src=x.cpu()
        ref=src.float().amax(dims).to(src.dtype)
        edge=edge_input(src)
        if i==1:
            # The last plane must affect every row, including each block's first and last rows.
            assert tuple(src.shape)==(4,128,4096) and src.dtype==torch.float16
            rows=torch.arange(n)
            peaks=edge.clone()
            peaks.fill_(-1.)
            peaks[-1,rows,torch.where(rows%2==0,4095,0)]=rows.to(src.dtype)+1
            peaks_ref=peaks.float().amax(dims).to(src.dtype)
            for plane in range(4):
                edge[plane,16+plane,4095-plane]=float("nan")
                edge[plane,24+plane,plane]=300+plane
        if i==0:
            assert tuple(src.shape)==(64,32768) and src.dtype==torch.bfloat16
            edge[9,24575]=float("nan")
            edge[11,24576]=500
            # Exercise both sides of common slab boundaries, including the last two rows.
            rows=torch.arange(12,n)
            cols=torch.tensor([0,8191,8192,16383,16384,24575,24576,32767])
            edge[rows,cols[rows%8]]=rows.to(edge.dtype)
        if i in (2,3):
            assert tuple(src.shape)==(2048,4096) and src.dtype==(torch.float16 if i==2 else torch.bfloat16)
            # Preserve the first six special rows. Alternate endpoints across all other
            # rows, including the last output row.
            rows=torch.arange(6,n)
            edge[rows,(rows%2)*4095]=(1+rows%240).to(src.dtype)
        edge_ref=edge.float().amax(dims).to(src.dtype)
        checks=[(src,ref),(edge,edge_ref)]
        if i==1:
            checks.append((peaks,peaks_ref))
            # Make each plane the winner in turn, alternating which half of a pair wins.
            for plane in range(4):
                pair=src.new_full(src.shape,-256.)
                values=(1 + (rows ^ (plane % 2))).to(src.dtype)
                pair[plane,rows,torch.where(rows%2==0,4095,0)]=values
                checks.append((pair,values))
        if i<4:
            probe=boundary_sample(src)
            checks.append((probe,probe.float().amax(dims).to(src.dtype)))
        checks.append((src,ref))
        print("START",run,cid,digest(src))
        order=["base","candidate"] if run!="reverse" else ["candidate","base"]
        kernels={}
        stats={}
        # Reuse the identical input and output addresses for both arms. Canary writes are not timed.
        stride=256 if i<2 else 1
        offset=256 if i<2 else 0
        storage=x.new_full((n*stride+512,),-777.)
        out=storage[offset:offset+n*stride:stride]
        assert x.data_ptr()%512==out.data_ptr()%512==0
        for tag in order:
            path,blocks,step=plan[i][tag]
            assert step==stride
            if path not in blobs:
                blob=Path(path).read_bytes()
                slot=len(blobs)
                assert lib.reg12(slot,blob,len(blob),b"_amax")==0
                blobs[path]=(slot,blob)
            slot,blob=blobs[path]
            kernels[tag]=slot,blocks
            for sample,expected in checks:
                x.copy_(sample)
                storage.fill_(-777.)
                sync()
                launch(tag,out)
                bits=verify(expected,i<4 and sample is probe)
                if bits is not None:
                    boundary_bits=bits
                assert digest(x.cpu())==digest(sample)
            stats[tag]=dict(blocks=blocks,stride=stride,offset=offset,output=digest(out.cpu()),npubin=sha256(blob).hexdigest(),
                            x_ptr=x.data_ptr(),out_ptr=out.data_ptr(),
                            random_bad=0,edge_bad=0,aligned_out_bad=0,records=[])
            if i==1:
                stats[tag]["last_plane_rows"]=n
                stats[tag]["paired_peak_checks"]=4
            if i==0:
                stats[tag]["slab_boundary_rows"]=len(rows)
            if i in (2,3):
                stats[tag]["endpoint_rows"]=len(rows)
            if i<4:
                stats[tag]["boundary_bits"]=boundary_bits
        print("ARMED",run,cid,order)
        for j in range(-WARMUP,REPEATS):
            if json.loads(Path("samples.jsonl").read_bytes().splitlines()[-1])["temp"]>=84:
                raise SystemExit("STOP conservative early stop at 84 C")
            s=order if (j//len(order))%2==0 else order[::-1]
            first=(j+i)%len(order)
            for pos,tag in enumerate(s[first:]+s[:first]):
                storage.fill_(-777.)
                timer.flush(timer.buf)
                sync()
                if j<0:
                    launch(tag,out)
                    continue
                path=root/"profiles"/run/cid/tag/f"repeat-{j:02d}"
                with _profile(path) as prof:
                    launch(tag,out)
                    prof.step()
                p=Path(prof.prof_if.prof_path)
                r=_parse_ffts_profile(p,1,exclude_name_marker=FLUSH_NAME)
                names=sorted(_resolve_kernel_names(p).values())
                assert r["profile_kernel_count"]==1 and not r["profile_excluded_kernel_count"] and r["latency_ms"]>0
                assert names and not any(FLUSH_NAME in t or "Slice" in t for t in names)
                verify(ref)
                stats[tag]["records"].append(dict(us=r["latency_ms"]*1000,span=r["kernel_span_ms"]*1000,
                                                   count=1,names=names,position=pos))
        assert digest(x.cpu())==digest(src)
        for tag,row in stats.items():
            us=mean(r["us"] for r in row["records"])
            print("RESULT",run,cid,tag,round(us,5),round(size/16000/us,4))
        result=dict(case=cid,params=item["params"],seed=item["seed"],declared_bytes=size,
                    input_sha256=digest(src),ref_sha256=digest(ref),data=stats)
        Path(f"{run}{i}.json").write_text(json.dumps(result,indent=2))
        case._release()
        print("CASE_DONE",run,i)
print("R35_DONE")
