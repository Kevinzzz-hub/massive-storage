"""Bounded verbatim control instructions from already-retrieved sources."""
import re
_CONTROLS=re.compile(r"\b(?:dial|knob|button|switch|lever|slider|timer)\b",re.I)
_ACTION=re.compile(r"\b(?:turn|press|push|rotate|set|first|before|until|then|activate|indicator|note|if)\b",re.I)
_STOP=set("what which how should does while during food doing time setting control watch watched out for the and with this that be of in to a an is it".split())
def build_procedure_focus(query,raw_candidates,max_chars=2500):
    controls={m.group().lower() for m in _CONTROLS.finditer(query or "")}
    if not controls or not re.search(r"\b(?:how|should|setting|operate|using|use|while|watch|precaution)\b",query,re.I):
        return ""
    topic=set(re.findall(r"[a-z]{3,}",query.lower()))-_STOP-controls
    candidates=[]
    for rank,row in enumerate(raw_candidates):
        text=str(row.get("raw_text",""))
        control_hits=controls & {m.group().lower() for m in _CONTROLS.finditer(text)}
        if not control_hits:
            continue
        overlap=len(topic & set(re.findall(r"[a-z]{3,}",text.lower())))
        if not overlap:
            continue
        candidates.append((overlap,len(control_hits),float(row.get("score",0)), -rank,row))
    if not candidates:
        return ""
    anchor=max(candidates,key=lambda x:x[:4])[4].get("file_ref")
    options=[]
    seen=set()
    for _,_,_,rank,row in candidates:
        if row.get("file_ref")!=anchor:
            continue
        parts=[x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n+",str(row.get("raw_text",""))) if x.strip()]
        for pos,part in enumerate(parts):
            if not controls & {m.group().lower() for m in _CONTROLS.finditer(part)}:
                continue
            indices=[pos]
            if pos and re.search(r"\b(?:note|if|before|first)\b",parts[pos-1],re.I):
                indices.insert(0,pos-1)
            if pos+1<len(parts) and re.match(r"(?i)(?:then|first|note|if|until|turn|press|set)\b",parts[pos+1]):
                indices.append(pos+1)
            excerpt=" ".join(parts[i] for i in indices)
            key=" ".join(excerpt.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            priority=3*len(_ACTION.findall(excerpt))+len(topic & set(re.findall(r"[a-z]{3,}",excerpt.lower())))
            options.append((priority,int(row.get("page_idx",0)),pos,excerpt))
    chosen=[]
    used=0
    for priority,page,pos,text in sorted(options,key=lambda x:-x[0]):
        line=f"[{anchor}, source page {page+1}] {text}"
        if used+len(line)+1<=max_chars:
            chosen.append((page,pos,line)); used+=len(line)+1
    if not chosen:
        return ""
    return ("Focused original control instructions (verbatim, not generated guidance):\n"+
            "\n".join(x[2] for x in sorted(chosen))+
            "\nCheck these control prerequisites and conditional steps as well as the requested action.")


def supplement_control_prerequisites(query, answer, focus):
    """Append one omitted activation prerequisite, quoted only from source."""
    controls={m.group().lower() for m in _CONTROLS.finditer(query or "")}
    if not controls or not focus:
        return answer, []
    candidates=[]
    for line in focus.splitlines():
        match=re.match(r"^\[([^\]]+)\]\s*(.*)",line)
        if not match:
            continue
        source,text=match.groups()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])",text):
            if not controls & {m.group().lower() for m in _CONTROLS.finditer(sentence)}:
                continue
            if (not re.search(r"\b(?:turn|press|push|rotate|set)\b",sentence,re.I)
                or not re.search(r"\b(?:until|before)\b.*\b(?:indicator|light|lamp|activat\w*)\b",sentence,re.I)):
                continue
            if len(sentence)>500:
                continue
            candidates.append((len(sentence),source,sentence))
    if not candidates:
        return answer,[]
    _,source,sentence=min(candidates)
    required_numbers=set(re.findall(r"\d+(?:\.\d+)?",sentence))
    given_numbers=set(re.findall(r"\d+(?:\.\d+)?",answer))
    if required_numbers<=given_numbers and re.search(r"\b(?:activat\w*|indicator|power light|lamp)\b",answer,re.I):
        return answer,[]
    supplement=f"Control prerequisite from the manual ({source}): {sentence}"
    marker="### References"
    if marker in answer:
        body,refs=answer.split(marker,1)
        answer=body.rstrip()+"\n\n"+supplement+"\n\n"+marker+refs
    else:
        answer=answer.rstrip()+"\n\n"+supplement
    return answer,[{"source":source,"verbatim_prerequisite":sentence}]
