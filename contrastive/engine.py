import time,pickle,os,tracemalloc
import multiprocessing as mp
import numpy as np
from .pairs import Registry
from .schedule import shard,balanced
from .towers import encode,pullback
from .objective import anchor_loss
from .gradients import parameter_sum
from .state import commit
from .transport import Session,worker_receive
from .meter import array_nbytes

# Anchor-row block for the per-participant global derivative scan.  The scan
# is an exact partition of the global anchor set (same 1/(2N) normalization as
# anchor_loss), so accumulating the owned rows over blocks reconstructs the
# full-batch feature derivatives.  Blocking keeps staged N x block score
# temporaries bounded regardless of how skewed the owned shard is.
DERIV_BLOCK_DEFAULT=64

def owned_global_scan(aa,bb,offset,m,scale,block=DERIV_BLOCK_DEFAULT):
    """Full global objective evaluated locally; return only owned feature rows.

    ``aa``/``bb`` are the complete published left/right feature sets in global
    occurrence order.  This participant owns the contiguous shard rows
    ``[offset, offset+m)`` and its tower caches correspond to exactly those
    rows.  Every block contribution is the same validated anchor_loss
    partition, hence the summed rows equal the merged global derivatives that
    the old coordinator fan-in produced -- without shipping any full
    candidate-set derivative matrix.

    Returns ``(loss, ga_owned[m,O], gb_owned[m,O], scale_gradient)``; the
    scalar loss/gradient are the complete-batch values because the scan covers
    every global anchor exactly once.
    """
    n=len(aa);od=aa.shape[1];orr=bb.shape[1]
    if m==0:
        return 0.0,np.zeros((0,od),dtype=np.float64),np.zeros((0,orr),dtype=np.float64),0.0
    hi=offset+m
    ga=np.zeros((m,od),dtype=np.float64)
    gb=np.zeros((m,orr),dtype=np.float64)
    loss=0.;gs=0.
    for start in range(0,n,block):
        ix=np.arange(start,min(start+block,n),dtype=np.int64)
        block_result=anchor_loss(aa,bb,ix,scale)
        block_loss,bga,bgb,bgs=block_result
        loss+=float(block_loss);gs+=float(bgs)
        # Rows owned by this shard receive this block's anchor and key terms.
        ga+=bga[offset:hi]
        gb+=bgb[offset:hi]
        # Release the block's full-candidate matrices before the next call so
        # staged peak stays bounded by one block's working set.
        del block_result,bga,bgb,block_loss,bgs,ix
    if not (np.isfinite(ga).all() and np.isfinite(gb).all()):
        raise ValueError('nonfinite owned feature derivative')
    return loss,ga,gb,gs

def _wsend(conn,step,phase,payload,meter):
    meter['array'][phase]=meter['array'].get(phase,0)+array_nbytes(payload)
    meter['pickle']+=len(pickle.dumps((step,phase,payload),protocol=5))
    conn.send((step,phase,payload))

# Each worker owns input vectors and encoder caches for its assigned occurrences.
# Only projected features cross the post-encoding boundary; final feature
# derivatives are reconstructed from the complete feature set inside the
# worker and never return as full candidate-set matrices.
def _worker(conn):
    try:
        block_cap=int(os.environ.get('ADC_DERIV_BLOCK',str(DERIV_BLOCK_DEFAULT)))
        while True:
            msg=conn.recv()
            if msg is None:return
            step,phase,payload=msg
            if phase!='start':raise RuntimeError('expected start')
            pairs,params,scale,crash=payload[:4]
            crash_after=payload[4] if len(payload)>4 else None
            if crash:os._exit(23)
            tracemalloc.start()
            meter={'array':{},'pickle':0}
            dl=params['left_w1'].shape[0];dr=params['right_w1'].shape[0]
            left=np.asarray([p.left for p in pairs],dtype=float).reshape(-1,dl)
            right=np.asarray([p.right for p in pairs],dtype=float).reshape(-1,dr)
            a,ca=encode(left,params,'left');b,cb=encode(right,params,'right')
            _wsend(conn,step,'features',(a,b,os.getpid()),meter)
            if crash_after=='features':os._exit(23)
            aa,bb,offset=worker_receive(conn,step,'global')
            if crash_after=='global':os._exit(23)
            m=len(pairs)
            # Match the staged score-temp footprint of this rank's own shard
            # when the shard is small; cap the block for large shards so the
            # redundant global scan never approaches the old N x N staging.
            block=max(1,min(block_cap,m)) if m else block_cap
            meter['block']=block
            loss,ga,gb,gs=owned_global_scan(aa,bb,int(offset),m,scale,block)
            pg=pullback(ga,ca,params,'left');pg.update(pullback(gb,cb,params,'right'))
            # Scalars are the complete global objective values from this
            # participant's own scan; the coordinator takes one non-empty rank.
            _wsend(conn,step,'parameter_gradient',(pg,loss,gs),meter)
            peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            _wsend(conn,step,'allocation_peak',(peak,meter),meter)
            del pairs,params,left,right,a,b,ca,cb,aa,bb,offset,loss,ga,gb,gs,pg,payload,msg
    except (EOFError,BrokenPipeError):pass
    finally:conn.close()

class Trainer:
    def __init__(self,world=2,timeout=15.):
        if not isinstance(world,int) or world<1:raise ValueError('positive world required')
        self.world=world;self.timeout=timeout;self._counter=0;self._workers=[];self._connections=[]
    def _start(self):
        context=mp.get_context('spawn')
        for _ in range(self.world):
            parent,child=context.Pipe();p=context.Process(target=_worker,args=(child,),daemon=True)
            p.start();child.close();self._workers.append(p);self._connections.append(parent)
    def close(self):
        # Never send a shutdown frame to a peer that may have stopped reading.
        for p in self._workers:
            if p.is_alive():p.terminate()
        for c in self._connections:c.close()
        for p in self._workers:
            p.join(timeout=2)
            if p.is_alive():p.kill();p.join()
        self._workers=[];self._connections=[]
    def __enter__(self):self._start();return self
    def __exit__(self,*args):self.close()
    def step(self,state,pairs,counts=None,crash_rank=None,crash_after=None):
        registry=Registry()
        for p in pairs:registry.add(p)
        if len(registry)!=len(pairs):raise ValueError('deduplicate retransmission before scheduling')
        counts=balanced(len(pairs),self.world) if counts is None else counts
        if len(counts)!=self.world:raise ValueError('one count per worker')
        pieces=shard(pairs,counts)
        if not pairs:return state,{'loss':0.,'worker_pids':[],'skipped':True,'worker_traced_peak_bytes':[],
                                  'payload_array_bytes_by_phase':{},'payload_meter':{'parent_array_by_phase':{},'parent_pickle_bytes':0,'workers':[]}}
        if not self._workers:self._start()
        self._counter+=1;session=Session(self._connections,self._counter,self.timeout);start=time.perf_counter()
        try:
            for rank,part in enumerate(pieces):
                crash=(rank==crash_rank)
                after=crash_after if crash else None
                session.send(rank,'start',(part,state.params,state.log_scale,crash,after))
            features=session.receive('features');a=np.concatenate([x[0] for x in features]);b=np.concatenate([x[1] for x in features])
            offset=0
            for rank,n in enumerate(counts):
                # Ownership mapping is control data: a scalar offset plus the
                # shard length the worker already knows from its start payload.
                session.send(rank,'global',(a,b,offset))
                offset+=n
            gradient_reports=session.receive('parameter_gradient')
            peak_reports=session.receive('allocation_peak')
            completed=[item[0] for item in gradient_reports]
            scalar_rank=next(r for r,n in enumerate(counts) if n>0)
            loss=float(gradient_reports[scalar_rank][1])
            scale_gradient=float(gradient_reports[scalar_rank][2])
            peaks=[item[0] for item in peak_reports]
            worker_meters=[item[1] for item in peak_reports]
            gradients=parameter_sum(completed,state.params)
            updated=commit(state,gradients,scale_gradient)
            by_phase=dict(session.array_bytes_sent)
            for wm in worker_meters:
                for phase,nbytes in wm['array'].items():
                    by_phase[phase]=by_phase.get(phase,0)+nbytes
            return updated,{'loss':loss,'gradients':gradients,'scale_gradient':scale_gradient,
                            'worker_pids':[x[2] for x in features],'worker_traced_peak_bytes':peaks,
                            'wire_bytes_sent':session.bytes_sent,'seconds':time.perf_counter()-start,
                            'counts':list(counts),'deriv_block':int(os.environ.get('ADC_DERIV_BLOCK',str(DERIV_BLOCK_DEFAULT))),
                            'payload_array_bytes_by_phase':by_phase,
                            'payload_meter':{'parent_array_by_phase':dict(session.array_bytes_sent),
                                             'parent_pickle_bytes':session.bytes_sent,
                                             'workers':worker_meters}}
        except BaseException:
            self.close()
            raise

def reference(state,pairs):
    if not pairs:return state,{'loss':0.}
    a,ca=encode(np.asarray([p.left for p in pairs],dtype=float),state.params,'left')
    b,cb=encode(np.asarray([p.right for p in pairs],dtype=float),state.params,'right')
    loss,ga,gb,gs=anchor_loss(a,b,np.arange(len(pairs)),state.log_scale)
    pg=pullback(ga,ca,state.params,'left');pg.update(pullback(gb,cb,state.params,'right'))
    return commit(state,pg,gs),{'loss':loss,'gradients':pg,'scale_gradient':gs}
