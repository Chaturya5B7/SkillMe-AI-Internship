import unittest
from agent import classify_ticket_category, check_refund_eligibility, process_ticket

class TestTools(unittest.TestCase):
    def test_shipping_before_bug_word(self):
        self.assertEqual(classify_ticket_category('delivery error')['category'], 'shipping')
    def test_refund_rules(self):
        self.assertTrue(check_refund_eligibility('ORD-1002')['eligible'])
        self.assertFalse(check_refund_eligibility('ORD-1005')['eligible'])
    def test_tool_round_cap(self):
        class Message:
            content = None
            def __init__(self, i):
                self.tool_calls = [type('Call', (), {'id':f'call_{i}', 'function':type('Fn', (), {'name':'classify_ticket_category','arguments':'{"text":"test"}'})()})()]
            def model_dump(self, **kwargs):
                return {'role':'assistant','tool_calls':[{'id':c.id,'type':'function','function':{'name':c.function.name,'arguments':c.function.arguments}} for c in self.tool_calls]}
        class Client:
            class chat:
                class completions:
                    counter=0
                    @classmethod
                    def create(cls, **kwargs):
                        cls.counter += 1
                        if kwargs.get('tools') is None:
                            msg = type('Final', (), {'tool_calls':None,'content':'{"category":"other","reply":"Please contact support."}'})()
                        else:
                            msg = Message(cls.counter)
                        return type('Resp', (), {'choices':[type('Choice', (), {'message':msg})()]})()
        result=process_ticket({'id':'CAP','subject':'Test','body':'Confusing input'},Client(),'mock',max_rounds=2)
        self.assertEqual(len(result['tools_called']),2)
        self.assertTrue(result['cap_hit'])

if __name__=='__main__':
    unittest.main()
