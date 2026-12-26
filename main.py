import os,sys
sys.setrecursionlimit(10000)

def solve(data):
    nums=list(map(int,data.split())); n=len(nums); pos=0; out=[]
    if not n: return b''
    T=nums[0]; pos=1
    for _ in range(T):
        U=nums[pos]; M=nums[pos+1]; pos+=2; masks=[]
        for i in range(M):
            k=nums[pos]; pos+=1; m=0
            for j in range(k): m|=1<<nums[pos]; pos+=1
            if m: masks.append(m)
        full=(1<<U)-1; union=0
        for m in masks: union|=m
        if union!=full:
            out.append('-1'); continue
        masks=list(dict.fromkeys(masks))
        masks.sort(key=lambda m:-m.bit_count())
        kept=[]
        for m in masks:
            if not any(m&k==m for k in kept): kept.append(m)
        masks=kept
        cover=[[] for _ in range(U)]
        for idx,m in enumerate(masks):
            mm=m
            while mm:
                b=mm&-mm; cover[b.bit_length()-1].append(idx); mm^=b
        # greedy upper bound
        rem=full; best=0
        while rem:
            m=max(masks,key=lambda x:(x&rem).bit_count()); rem&=~m; best+=1
        maxcov=masks[0].bit_count()
        # iterative deepening DFS (decision: cover within limit)
        # lower bounds: ceil(bits/maxcov), packing of elements no two share a subset
        def packing_lb(rem):
            cnt=0; blocked=0; mm=rem
            while mm:
                b=mm&-mm; mm^=b
                if blocked&b: continue
                cnt+=1
                e=b.bit_length()-1
                for i in cover[e]: blocked|=masks[i]
            return cnt
        seen={}
        def can(rem,limit):
            if not rem: return True
            if limit<=0: return False
            bits=rem.bit_count()
            if (bits+maxcov-1)//maxcov>limit: return False
            if packing_lb(rem)>limit: return False
            prev=seen.get(rem)
            if prev is not None and prev>=limit: return False
            seen[rem]=limit
            # branch on uncovered element with fewest options
            cand=None; mm=rem
            while mm:
                b=mm&-mm; e=b.bit_length()-1; mm^=b
                opts=[i for i in cover[e]]
                if cand is None or len(opts)<len(cand):
                    cand=opts
                    if len(opts)<=2: break
            cand.sort(key=lambda i:-(masks[i]&rem).bit_count())
            for i in cand:
                if can(rem & ~masks[i],limit-1): return True
            return False
        lb=max((U+maxcov-1)//maxcov,packing_lb(full))
        ans=best
        for limit in range(lb,best):
            seen.clear()
            if can(full,limit): ans=limit; break
        out.append(str(ans))
    return ('\n'.join(out)+'\n').encode()

def main():
    indir=os.environ.get('MAKEFUN_INPUT_DIR','/input'); outdir=os.environ.get('MAKEFUN_OUTPUT_DIR','/output')
    try: names=[x for x in os.listdir(indir) if x.endswith('.in')]
    except OSError: names=[]
    if names:
        os.makedirs(outdir,exist_ok=True)
        for name in names:
            with open(os.path.join(indir,name),'rb') as f: data=f.read()
            with open(os.path.join(outdir,name[:-3]+'.out'),'wb') as f: f.write(solve(data))
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))
main()
