"""Time Search-R1 requests against a running dense retriever. Requires requests."""
import argparse
import hashlib
import json
import math
import statistics
import time

import requests

QUERIES = """What is the capital of France?
Who wrote Pride and Prejudice?
"Barry Bonds" reality television show starring him
Where is the Great Barrier Reef?
Which element has the chemical symbol Au?
Who painted the Mona Lisa?
Where was Marie Curie born?
Who founded the city of Alexandria?
What is the longest river in South America?
Who directed the film Spirited Away?
What is the highest point on the African continent?
Who composed the Four Seasons?
How many players are on a baseball team?
Who was the first person to walk on the Moon?
When did the Berlin Wall fall?
What is the largest planet in the Solar System?
Where is Machu Picchu located?
What is the speed of light in vacuum?
Who discovered penicillin?
What language is spoken in Brazil?
Which author created the detective Sherlock Holmes?
What ocean separates Africa from Australia?
Who wrote The Hobbit?
Which city hosted the 2008 Summer Olympics?
What is the largest lake in North America by area?
Where was the inventor Nikola Tesla born?
Which mountain range separates France from Spain?
Who wrote The Old Man and the Sea?
Where does the Danube river end?
Who was the first president of the United States?
What instrument did Louis Armstrong play?
What is the main ingredient in traditional hummus?
What is the capital of Finland?
Which city is home to the Louvre museum?
Who designed the Sydney Opera House?
What is the largest desert in Asia?
What gas do plants absorb during photosynthesis?
When was the first modern Olympic Games held?
Where is Mount Fuji located?
Who was the first woman in space?
Which country is home to the ancient city of Petra?
What is the chemical formula for water?
Which band released Abbey Road?
What is the name of Saturn's largest moon?
Who created the Python programming language?
What city do the Pittsburgh Pirates play in?
Who wrote A Brief History of Time?
What is the boiling point of water at sea level?
Where is the headquarters of the United Nations?
Which scientist proposed the theory of general relativity?
How many bones are in the adult human skeleton?
Who painted The Starry Night?
Which country won the 2014 FIFA World Cup?
When was the Panama Canal opened?
Who wrote the novel Frankenstein?
What is the currency of Switzerland?
Which architect designed the Guggenheim Museum in Bilbao?
What is the largest island in the Mediterranean Sea?
Who invented the World Wide Web?
Where is the observatory that defines the prime meridian?
What country is the city of Kyoto in?
Which spacecraft first landed humans on the moon?
Which river flows through London?
What is the largest mammal on Earth?""".splitlines()
assert len(set(QUERIES)) == len(QUERIES) == 64


def run(url, batch, count, warmups):
    times = []
    checksums = hashlib.sha256()
    size = 0
    for i in range(-warmups, count):
        queries = [QUERIES[(i * batch + j) % len(QUERIES)] for j in range(batch)]
        payload = {"queries": queries, "topk": 3, "return_scores": True}
        start = time.perf_counter()
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        rows = response.json()["result"]
        elapsed = time.perf_counter() - start
        if len(rows) != batch:
            raise ValueError("Missing queries")
        for hits in rows:
            scores = [hit["score"] for hit in hits]
            if (len(hits) != 3 or not all(map(math.isfinite, scores))
                    or scores != sorted(scores, reverse=True)
                    or not all(hit["document"]["contents"].strip() for hit in hits)):
                raise ValueError("Expected three nonempty documents in descending score order")
        if i >= 0:
            times.append(elapsed)
            size += len(response.content)
            checksums.update(response.content)
    seconds = sum(times)
    return dict(batch=batch, requests=count, queries=batch*count, warmup_requests=warmups,
                seconds=seconds, mean_ms=1000*statistics.mean(times),
                p50_ms=1000*statistics.median(times),
                p95_ms=1000*sorted(times)[math.ceil(.95*count)-1],
                qps=batch*count/seconds, bytes=size, sha256=checksums.hexdigest(),
                request_ms=[round(t*1000, 3) for t in times])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--requests", type=int, default=64)
    args = parser.parse_args()
    if min(args.batches) <= 0 or args.requests <= 0 or args.warmup < 0:
        parser.error("Use positive batches and request counts and nonnegative warmup")
    for batch in args.batches:
        t0 = time.monotonic()
        result = run(args.url, batch, args.requests, args.warmup)
        result.update(t0=t0, t1=time.monotonic())
        print(json.dumps(result), flush=True)
