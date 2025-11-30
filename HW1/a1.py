
import langmodel
import math
import numpy as np

def editDistance(s1 : str, s2 : str) -> np.ndarray:
	
	M = np.zeros((len(s1)+1,len(s2)+1))
	
	for j in range(len(s2) + 1) :
		M[0][j] = j

	for i in range(len(s1) + 1) :
		M[i][0] = i

	for i in range(1, len(s1) + 1) :
		for j in range(1, len(s2) + 1) :
			insertion = M[i][j - 1] + 1
			deletion = M[i - 1][j] + 1
			substitution = M[i - 1][j - 1] + (s1[i - 1] != s2[j - 1])
			M[i][j] = min(insertion, deletion, substitution)
			if (i > 1) :
				M[i][j] = min(M[i][j], M[i - 2][j - 1] + 1)
			if (j > 1) :
				M[i][j] = min(M[i][j], M[i - 1][j - 2] + 1)

	return M


def editWeight(s1 : str, s2 : str, Weight : dict[tuple[str,str],float]) -> float:

	M = np.zeros((len(s1)+1,len(s2)+1))
	
	for j in range(1, len(s2) + 1) :
		M[0][j] = M[0][j - 1] + Weight[("", s2[j - 1])]

	for i in range(1, len(s1) + 1) :
		M[i][0] = M[i - 1][0] + Weight[(s1[i - 1], "")]

	for i in range(1, len(s1) + 1) :
		for j in range(1, len(s2) + 1) :
			insertion = M[i][j - 1] + Weight[("", s2[j - 1])]
			deletion = M[i - 1][j] + Weight[(s1[i - 1], "")]
			substitution = M[i - 1][j - 1] + Weight[s1[i - 1], s2[j - 1]]
			M[i][j] = min(insertion, deletion, substitution)
			if i > 1 and (s1[i - 2 : i], s2[j - 1]) in Weight:
				M[i][j] = min(M[i][j], M[i - 2][j - 1] + Weight[(s1[i - 2: i], s2[j - 1])])
			if j > 1 and (s1[i - 1], s2[j - 2 : j]) in Weight:
				M[i][j] = min(M[i][j], M[i - 1][j - 2] + Weight[(s1[i - 1], s2[j - 2: j])])
	
	return M[len(s1)][len(s2)]


def bestAlignment(s1 : str, s2 : str) -> list[tuple[str,str]]:
	
	M = editDistance(s1, s2)
	alignment = []
	
	i = len(s1)
	j = len(s2)
	while i != 0 or j != 0 :
		currentI = i
		currentJ = j
		if i > 0 and j > 0 and s1[i - 1] == s2[j - 1] and M[i][j] == M[i - 1][j - 1] :
			alignment.append((s1[i - 1], s2[j - 1]))
			i = i - 1
			j = j - 1
			continue
		candidates = []
		if i > 0 and j > 0 and M[i][j] == M[i - 1][j - 1] + 1:
			candidates.append((M[i - 1][j - 1], (i - 1, j - 1)))
		if i > 0 and M[i][j] == M[i - 1][j] + 1:
			candidates.append((M[i - 1][j], (i - 1, j)))
		if j > 0 and M[i][j] == M[i][j - 1] + 1:
			candidates.append((M[i][j - 1], (i, j - 1)))
		if i > 1 and j > 0 and M[i][j] == M[i - 2][j - 1] + 1:
			candidates.append((M[i - 2][j - 1], (i - 2, j - 1)))
		if i > 0 and j > 1 and M[i][j] == M[i - 1][j - 2] + 1:
			candidates.append((M[i - 1][j - 2], (i - 1, j - 2)))
		if not candidates:
			continue
		value, (i,j)= min(candidates, key = lambda x : (x[0]))

		if i == currentI - 2 and j == currentJ - 1:
			alignment.append((s1[i:i+2], s2[j:j+1]))
		elif i == currentI - 1 and j == currentJ - 2 :
			alignment.append((s1[i:i+1], s2[j:j+2]))
		elif i == currentI - 1 and j == currentJ - 1 :
			alignment.append((s1[i], s2[j]))
		elif i == currentI - 1 and j == currentJ :
			alignment.append((s1[i], ''))
		elif i == currentI and j == currentJ - 1 :
			alignment.append(('', s2[j]))

	
	alignment.reverse()
			
	return alignment

def trainWeights(corpus : list[tuple[str,str]]) -> dict[tuple[str,str],float]:
	
	ids = subs = ins = dels = splits = merges = 0
	print(len(corpus))
	i = 1
	for q,r in corpus:
		print(q, r)
		i = i + 1
		alignment = bestAlignment(q,r)
		for op in alignment:
			if len(op[0]) == 1 and  len(op[1]) == 1 and op[0] == op[1]: ids += 1
			elif len(op[0]) == 1 and  len(op[1]) == 1: subs += 1
			elif len(op[0]) == 0 and  len(op[1]) == 1: ins += 1
			elif len(op[0]) == 1 and  len(op[1]) == 0: dels += 1
			elif len(op[0]) == 1 and  len(op[1]) == 2: splits += 1
			elif len(op[0]) == 2 and  len(op[1]) == 1: merges += 1
	N = ids + subs + ins + dels + splits + merges

	weight = {}
	for a in langmodel.alphabet:
		weight[(a,a)] = - math.log( ids / N )
		weight[(a,'')] = - math.log( dels / N )
		weight[('',a)] = - math.log( ins / N )
		for b in langmodel.alphabet:
			if a != b:
				weight[(a,b)] = - math.log( subs / N )
			for c in langmodel.alphabet:
				if a != c and b != c:
					weight[(a+b,c)] = - math.log( merges / N )
					weight[(c,a+b)] = - math.log( splits / N )

	return weight


def generateEdits(q : str) -> list[str]:

	edits = []

	for i in range(0, len(q) + 1) :
		for letter in langmodel.alphabet :
			edits.append(q[:i] + letter + q[i:])
	
	for i in range(0, len(q)) :
		edits.append(q[:i] + q[i + 1:])
	
	for i in range(0, len(q)) :
		for letter in langmodel.alphabet :
				edits.append(q[:i] + letter + q[i + 1:])

	for i in range(len(q)):
		for j in range(len(langmodel.alphabet)):
			for k in range(len(langmodel.alphabet)) :
				edits.append(q[:i] + langmodel.alphabet[j] + langmodel.alphabet[k] + q[i + 1:])

	for i in range(len(q) - 1):
		for letter in langmodel.alphabet:
			edits.append(q[:i] + letter + q[i + 2:])

	return edits

def generateCandidates(query : str, dictionary : dict[str, int]) -> list[str]:
	
	def allWordsInDictionary(q : str) -> bool:
		return all(w in dictionary for w in q.split())

	L=[]
	if allWordsInDictionary(query):
		L.append(query)
	A = generateEdits(query)
	pb = langmodel.progressBar()
	pb.start(len(A))
	for query1 in A:
		if allWordsInDictionary(query1):
			L.append(query1)
		pb.tick()
		for query2 in generateEdits(query1):
			if allWordsInDictionary(query2):
				L.append(query2)
	pb.stop()
	return L

def correctSpelling(r : str, model : langmodel.MarkovModel, weights : dict[tuple[str,str],float], mu : float = 1.0, alpha : float = 0.9):
	
	L = generateCandidates(r, model.kgrams[tuple()])
	best = float('inf')
	answer = ""
	for candidate in L :
		weight = editWeight(r, candidate, weights)
		modelProb = model.sentenceLogProbability(candidate.split(), alpha)
		newProb = - modelProb - mu * weight
		if best > newProb:
			best = newProb
			answer = candidate
	
	return answer



