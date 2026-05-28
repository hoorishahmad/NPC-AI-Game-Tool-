using UnityEngine;
using Unity.Sentis;

public class OnClickClassifySentis2 : MonoBehaviour
{
    public Camera cam;
    public ModelAsset modelAsset;

    private Model runtimeModel;
    private Worker worker;

    // Normalization values from Python
    float mean_size = 2.2452273f;
    float mean_dist = 7.949461f;

    float std_size = 1.022482f;
    float std_dist = 4.0391088f;

    void Start()
    {
        if (cam == null) cam = Camera.main;

        runtimeModel = ModelLoader.Load(modelAsset);
        worker = new Worker(runtimeModel, BackendType.CPU);
    }

    void OnDestroy()
    {
        worker?.Dispose();
    }

    void Update()
    {
        if (!Input.GetMouseButtonDown(0)) return;

        Ray ray = cam.ScreenPointToRay(Input.mousePosition);
        if (!Physics.Raycast(ray, out RaycastHit hit)) return;

        GameObject obj = hit.collider.gameObject;

        float size = obj.transform.localScale.magnitude;
        Vector3 camFlat = new Vector3(cam.transform.position.x, 0f, cam.transform.position.z);
        Vector3 objFlat = new Vector3(obj.transform.position.x, 0f, obj.transform.position.z);
        float dist = Vector3.Distance(camFlat, objFlat);


        int cls = Predict(size, dist);
        Paint(obj, cls);

        Debug.Log($"{obj.name} | size={size:F2} dist={dist:F2} => {Label(cls)}");
        Debug.Log($"RAW size={size:F2} dist={dist:F2}");

    }


    int Predict(float size, float dist)
    {
        // Apply same normalization as training
        float norm_size = (size - mean_size) / std_size;
        float norm_dist = (dist - mean_dist) / std_dist;

        using var input = new Tensor<float>(
            new TensorShape(1, 2),
            new float[] { norm_size, norm_dist }
        );

        worker.Schedule(input);

        var output = worker.PeekOutput() as Tensor<float>;
        float[] scores = output.DownloadToArray();

        int best = 0;
        for (int i = 1; i < scores.Length; i++)
            if (scores[i] > scores[best]) best = i;

        return best;
    }

    void Paint(GameObject obj, int cls)
    {
        var r = obj.GetComponent<Renderer>();
        if (!r) return;

        if (cls == 0) r.material.color = Color.green;   // Friendly
        else if (cls == 1) r.material.color = Color.red; // Danger
        else r.material.color = Color.yellow;            // Neutral
    }

    string Label(int cls) =>
        cls == 0 ? "Friendly" :
        cls == 1 ? "Danger" : "Neutral";
}
