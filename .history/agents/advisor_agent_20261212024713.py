
>> 
>> $result | ConvertTo-Json -Depth 10
{
    "answer":  "**Possible causes supported by the evidence**  \n- Migraine (most common cause of recurrent moderate‑to‑severe headache).  \n- Tension‑type headache (general mention of headache types).  \n- Serious intracranial conditions: brain tumor, subarachnoid hemorrhage, meningitis, giant cell arteritis, idiopathic intracranial hypertension, chronic meningitis.  \n\n**Precautions supported by the evidence**  \n- Be aware of risk factors for headache and serious complications:  \n  - Exposure to drugs, substances (especially caffeine), and toxins.  \n  - Recent lumbar puncture.  \n  - Immunosuppressive disorders or intravenous drug use (infection risk).  \n  - Hypertension (risk of brain hemorrhage).  \n  - Cancer (risk of brain metastases).  \n  - Dementia, trauma, coagulopathy, use of anticoagulants, or ethanol (risk of subdural hematoma).  \n- In emergency settings, up to 5 % of patients with headache have a serious underlying neurologic disorder; professional evaluation is advised when risk factors or warning signs are present.  \n\n**Warning signs supported by the evidence**  \n- Acute, severe headache with stiff neck and fever → suggests meningitis.  \n- Photophobia, nausea, vomiting, and accentuation of pain with eye movement → also suggest meningitis.  \n- Progressive headache with visual changes (transient obscuration of vision), diplopia, or pulsatile tinnitus → may indicate idiopathic intracranial hypertension.  \n- Focal neurologic deficits, lethargy, or vomiting in a patient with headache may suggest chronic meningitis or other serious pathology.  \n\n**Information not covered by the available evidence**  \n- The documents do not provide specific self‑care steps (e.g., hydration, sleep, diet, exercise, or home remedies).  \n- No recommendations for medication use, preventive regimens, or diagnostic procedures are given in the evidence.",
    "confidence":  50,
    "confidence_label":  "Partially supported",
    "latency_ms":  5511.04,
    "status":  "review_required",
    "task_type":  "advice",
    "validation":  {
                       "explanation":  "Most claims are directly supported by the evidence excerpts, while the mention of tension‑type headache and the assertion that the documents lack self‑care or medication guidance are not backed by the provided evidence.",
                       "is_valid":  false,
                       "supported_claims":  [
                                                "Migraine (most common cause of recurrent moderate‑to‑severe headache)",
                                                "Serious intracranial conditions: brain tumor, subarachnoid hemorrhage, meningitis, giant cell arteritis, idiopathic intracranial hypertension, chronic meningitis",
                                                "Exposure to drugs, substances (especially caffeine), and toxins is a risk factor for headache",
                                                "Recent lumbar puncture is a risk factor for headache",
                                                "Immunosuppressive disorders or intravenous drug use increases infection risk",
                                                "Hypertension is a risk factor for brain hemorrhage",
                                                "Cancer is a risk factor for brain metastases",
                                                "Dementia, trauma, coagulopathy, use of anticoagulants, or ethanol increase risk of subdural hematoma",
                                                "In emergency settings, approximately 5 % of patients with headache have a serious underlying neurologic disorder",
                                                "Acute, severe headache with stiff neck and fever suggests meningitis",
                                                "Photophobia, nausea, vomiting, and accentuation of pain with eye movement suggest meningitis",
                                                "Progressive headache with visual changes, diplopia, or pulsatile tinnitus may indicate idiopathic intracranial hypertension",
                                                "Focal neurologic deficits, lethargy, or vomiting in a patient with headache may suggest chronic meningitis or other serious pathology"
                                            ],
                       "unsupported_claims":  [
                                                  "Tension‑type headache (general mention of headache types)",
                                                  "Information not covered by the available evidence (documents do not provide specific self‑care steps, medication recommendations, etc.)"
                                              ],
                       "verdict":  "partially_supported"
                   }