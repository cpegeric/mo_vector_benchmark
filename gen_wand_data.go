// Generates 1M Chinese documents (<=256 chars each) for the WAND-vs-jieba
// benchmark. Words are sampled from jieba.dict.utf8 weighted by the dict
// frequency, so both parsers segment the same vocabulary and there is a
// realistic Zipfian df skew. Output CSV: id,"body".
//
//	go run ./erictest/genwand -n 1000000 -o wand1m.csv
package main

import (
	"bufio"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"strconv"
	"strings"
)


func isCJK(s string) bool {
	for _, r := range s {
		if r < 0x4E00 || r > 0x9FFF {
			return false
		}
	}
	return true
}

func main() {
	n := flag.Int("n", 1000000, "number of documents")
	dict := flag.String("dict", "/Users/eric/github/matrixone/pkg/monlp/tokenizer/dict/jieba.dict.utf8", "path to jieba.dict.utf8")
	out := flag.String("o", "wand1m.csv", "output csv path")
	maxChars := flag.Int("max", 256, "max chars per doc")
	vocabMax := flag.Int("vocab", 20000, "vocabulary size")
	flag.Parse()

	f, err := os.Open(*dict)
	if err != nil {
		panic(err)
	}
	var vocab []string
	var cum []int64
	var total int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		w := fields[0]
		rc := len([]rune(w))
		if rc < 2 || rc > 3 || !isCJK(w) {
			continue
		}
		freq, _ := strconv.ParseInt(fields[1], 10, 64)
		if freq <= 0 {
			freq = 1
		}
		vocab = append(vocab, w)
		total += freq
		cum = append(cum, total)
		if len(vocab) >= *vocabMax {
			break
		}
	}
	f.Close()
	if len(vocab) == 0 {
		panic("no vocab loaded; run from repo root")
	}
	fmt.Printf("vocab=%d total_freq=%d\n", len(vocab), total)

	// frequency-weighted sampler (binary search over cumulative freq)
	pick := func(rng *rand.Rand) string {
		r := rng.Int63n(total)
		lo, hi := 0, len(cum)-1
		for lo < hi {
			mid := (lo + hi) / 2
			if cum[mid] <= r {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		return vocab[lo]
	}

	of, err := os.Create(*out)
	if err != nil {
		panic(err)
	}
	w := bufio.NewWriterSize(of, 1<<20)
	rng := rand.New(rand.NewSource(20260619))
	var b strings.Builder
	for id := 1; id <= *n; id++ {
		b.Reset()
		target := 80 + rng.Intn(*maxChars-80+1) // 80..max chars
		runes := 0
		for runes < target {
			word := pick(rng)
			b.WriteString(word)
			runes += len([]rune(word))
		}
		body := b.String()
		if r := []rune(body); len(r) > *maxChars {
			body = string(r[:*maxChars])
		}
		w.WriteString(strconv.Itoa(id))
		w.WriteString(",\"")
		w.WriteString(body)
		w.WriteString("\"\n")
	}
	w.Flush()
	of.Close()
	fmt.Printf("wrote %d docs to %s\n", *n, *out)
}
