# Marcus Johansson

Mariehamn, Finland · [GitHub](https://github.com/marcusjihansson) · [LinkedIn](https://www.linkedin.com/in/marcus-frid-johansson/)

31 December 2026

**Revolut · Applied AI Engineer, Product team**

Dear Revolut hiring team,

At VF Investment in Barcelona, some of my clients were buying cryptocurrency for the first time. When I raised concerns about Terra/LUNA and Bitcoin, I had to explain what I saw in the market and what it meant for their exposure. That experience still shapes how I build financial software. I want the person acting on an answer to be able to check it.

After my MSc, I continued researching markets for my own investments while studying AI. Those interests came together in [Financial Report QA](https://github.com/marcusjihansson/financial-report-qa). Ask how much revenue grew and you can trace the calculation back to two table cells. Ask about a missing year and the assistant shows you why it can’t answer.

I first tested whether a model could learn when to search again. On HotpotQA, a single search beat every adaptive strategy I tested by roughly five F1 points. I dropped that approach. For financial reports, I trained the search model directly on more than 17,000 question–passage pairs. Keeping the rest of the system fixed, I measured a **13.1-point gain in answer F1** on 300 financial questions.

Checking the citations revealed a risk the score alone missed. Of the 659 runs that produced an answer, 272 cited material outside the table and passages assigned to that question. Two companies can report revenue for the same year. A calculation can be perfectly accurate for the wrong company.

That’s what draws me to the Applied AI Engineer role on Revolut’s Product team. I want to help decide which errors should block a launch. Consider a customer asking, “Why was I charged this fee?” An assistant could quote a genuine fee schedule for a different plan. I’d work with designers and data scientists to test whether checking the plan and transaction date before searching reduces those errors. I’d measure how often customers get the right explanation, how long it takes and how often we ask them for information we already have.

I’d welcome the opportunity to walk you through the [released application](https://github.com/marcusjihansson/financial-report-qa/releases/tag/v0.2.0) and discuss how your team evaluates financial AI features. I’m based in Finland and open to relocation across Europe, including Portugal, Poland, Germany, France and Spain.

Best regards,  
Marcus Johansson
