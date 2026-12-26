"""Right-handed millimeter layout, top of the keycaps is z = 0."""
def keys():
    rows=[
        (['esc',*['F'+str(i) for i in range(1,13)],'del','ins'],[]),
        (list('`1234567890-=')+['back'],[(13,2)]),
        (['tab']+list('QWERTYUIOP[]')+['\\'],[(0,1.5),(13,1.5)]),
        (['caps']+list("ASDFGHJKL;'")+['enter'],[(0,1.75),(12,2.25)]),
        (['shift']+list('ZXCVBNM,./')+['shift','^'],[(0,2.25),(11,1.75)]),
        (['ctrl','opt','alt','','alt','fn','<','v','>'],[(0,1.25),(1,1.25),(2,1.25),(3,6.25)]),
    ]
    for row,(labels,wide) in enumerate(rows):
        x=70-15*19
        for name in labels:
            w=dict(wide).get(labels.index(name),1)
            if name in ('shift','alt') and x>-50:
                w=1.75 if name=='shift' else 1
            yield (x+9.5*w,47.5-19*row,w*19-3.5,name)
            x+=w*19
        assert abs(x-70)<.01,(row,x)
