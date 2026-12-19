#!/usr/bin/env python3
"""Simulated annealing optimiser applied to the travelling salesman problem with a cooling schedule."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def tour_length(tour,cities):
    total=0.0
    for i in range(len(tour)):
        a=cities[tour[i]]; b=cities[tour[(i+1)%len(tour)]]
        total+=math.hypot(a[0]-b[0],a[1]-b[1])
    return total

def neighbour(tour):
    new=tour[:]; i,j=sorted(random.sample(range(len(tour)),2))
    if random.random()<0.5:
        new[i],new[j]=new[j],new[i]
    else:
        new[i:j+1]=reversed(new[i:j+1])
    return new

def anneal(cities,steps=20000,t_start=2.0,t_end=0.01):
    tour=list(range(len(cities))); random.shuffle(tour)
    current=tour_length(tour,cities); best,best_len=tour[:],current
    accepted=0; history=[]
    for step in range(steps):
        frac=step/steps
        temp=t_start*(t_end/t_start)**frac
        cand=neighbour(tour); cand_len=tour_length(cand,cities)
        delta=cand_len-current
        if delta<0 or random.random()<math.exp(-delta/temp):
            tour,current=cand,cand_len; accepted+=1
            if current<best_len: best,best_len=tour[:],current
        if step%4000==0: history.append((step,round(temp,3),round(current,2),round(best_len,2)))
    return best,best_len,accepted,history

def greedy_tour(cities):
    unvisited=set(range(1,len(cities))); tour=[0]
    while unvisited:
        last=cities[tour[-1]]
        nxt=min(unvisited,key=lambda i:math.hypot(cities[i][0]-last[0],cities[i][1]-last[1]))
        tour.append(nxt); unvisited.remove(nxt)
    return tour

def main():
    print("=== Simulated Annealing Optimiser Lab ===")
    cities=[(random.uniform(0,10),random.uniform(0,10)) for _ in range(16)]
    greedy=greedy_tour(cities)
    print(f"Greedy nearest-neighbour tour length: {tour_length(greedy,cities):.2f}")
    best,best_len,accepted,history=anneal(cities)
    print("Annealing trace (step, temp, current, best):")
    for row in history: print(" ",row)
    print(f"Annealed tour length: {best_len:.2f} (accepted {accepted} moves)")
    print("Best tour order:",best)
    # 1D function minimisation demo
    f=lambda x: x*x+3*math.sin(5*x)
    x=random.uniform(-3,3); cur=f(x); best_x,best_f=x,cur
    for step in range(5000):
        temp=1.5*(0.001/1.5)**(step/5000)
        cand=x+random.gauss(0,0.4); val=f(cand)
        if val<cur or random.random()<math.exp(-(val-cur)/temp): x,cur=cand,val
        if cur<best_f: best_x,best_f=x,cur
    print(f"1D demo: minimum near x={best_x:.3f}, f={best_f:.3f}")

if __name__=="__main__":
    main()
