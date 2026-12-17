import unittest
from .experience_audit import audit,read,HISTORY
from .experience_eval import trial
from .experience import consolidate,choose


class SkillExperience(unittest.TestCase):
    def setUp(self):
        self.bank=read('bank')
        self.rows=read(f'dev-{HISTORY[0]}')

    def test_duplicate_and_incomplete(self):
        for rows in [self.rows+self.rows,self.rows[1:]]:
            with self.assertRaises(ValueError):
                consolidate(rows,self.bank['prototype'])

    def test_one_source_cannot_promote(self):
        copies=[dict(r,case=r['case']+i*10) for i in range(10) for r in self.rows]
        small=consolidate(copies,self.bank['prototype'])
        self.assertEqual(choose(small,2.),'common')
        self.assertEqual(choose(self.bank,2.),'damped')
        for value in [float('nan'),5.,1.]:
            self.assertEqual(choose(self.bank,value),'common')

    def test_negative_evidence_and_restore(self):
        rows=[r for s in HISTORY for r in read(f'dev-{s}')]
        for s in range(10):
            rows.extend(dict(r,seed=s,credit=float(r['mode']=='common')) for r in self.rows)
        updated=consolidate(rows,self.bank['prototype'])
        self.assertEqual(choose(updated,2.),'common')
        self.assertEqual(choose(read('versions')[-1],2.),'damped')

    def test_replay(self):
        plan=read('plan-307')
        for r in read('test-307')[:20]:
            if r['mode']=='memory':
                result=trial(plan,self.bank,307,r['case'],'memory',r['strength'])
                self.assertEqual(dict(result,strength=r['strength']),r)

    def test_audit(self):
        self.assertEqual(audit(),read('audit'))
